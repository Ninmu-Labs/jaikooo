; ============================================================================
; Wave 10A: ds41_mla_fp32_splitk_w32 + ds41_mla_splitk_reduce_w32
; 0 B LDS, 0 barriers, 100% IEEE FP32 exact Split-K Flash-MLA Decode!
; ============================================================================
define internal float @w10_wave_sum(float %v) alwaysinline {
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

define internal <4 x float> @w10_v4_fma_s(<4 x float> %a, float %s, <4 x float> %c) alwaysinline {
  %v0 = insertelement <4 x float> poison, float %s, i32 0
  %sv = shufflevector <4 x float> %v0, <4 x float> poison, <4 x i32> zeroinitializer
  %r  = call <4 x float> @llvm.fma.v4f32(<4 x float> %a, <4 x float> %sv, <4 x float> %c)
  ret <4 x float> %r
}

define internal <4 x float> @w10_v4_mul_s(<4 x float> %a, float %s) alwaysinline {
  %v0 = insertelement <4 x float> poison, float %s, i32 0
  %sv = shufflevector <4 x float> %v0, <4 x float> poison, <4 x i32> zeroinitializer
  %r  = fmul <4 x float> %a, %sv
  ret <4 x float> %r
}

define amdgpu_kernel void @ds41_mla_fp32_splitk_w32(
    ptr addrspace(1) noalias readonly %q,
    ptr addrspace(1) noalias readonly %swa_lin,
    ptr addrspace(1) noalias readonly %k_comp,
    ptr addrspace(1) noalias readonly %topk_arr,
    ptr addrspace(1) noalias readonly %sinks,
    ptr addrspace(1) noalias %part_ml,
    ptr addrspace(1) noalias %part_o,
    i32 %local_n_head, i32 %n_prev,
    i32 %use_comp, i32 %base_ncomp, i32 %has_pend, i32 %ratio, i32 %topk_k,
    i32 %n_splits, float %kq_scale) #0 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %gh   = udiv i32 %gid, %n_splits
  %sp   = urem i32 %gid, %n_splits
  %b    = udiv i32 %gh, %local_n_head
  %h    = urem i32 %gh, %local_n_head
  %b64  = zext i32 %b to i64
  %h64  = zext i32 %h to i64
  %gh64 = zext i32 %gh to i64
  %g64  = zext i32 %gid to i64
  %is_sp0 = icmp eq i32 %sp, 0
  %qoff = shl i64 %gh64, 9
  %qh   = getelementptr inbounds float, ptr addrspace(1) %q, i64 %qoff
  %psink = getelementptr inbounds float, ptr addrspace(1) %sinks, i64 %h64
  %sink  = load float, ptr addrspace(1) %psink, align 4
  %lane4   = shl i32 %lane, 2
  %lane4_64 = zext i32 %lane4 to i64
  %pq0 = getelementptr inbounds float, ptr addrspace(1) %qh, i64 %lane4_64
  %pq1 = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 128
  %pq2 = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 256
  %pq3 = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 384
  %qv0 = load <4 x float>, ptr addrspace(1) %pq0, align 16
  %qv1 = load <4 x float>, ptr addrspace(1) %pq1, align 16
  %qv2 = load <4 x float>, ptr addrspace(1) %pq2, align 16
  %qv3 = load <4 x float>, ptr addrspace(1) %pq3, align 16
  %np_b = add i32 %n_prev, %b
  %tpos = add i32 %np_b, 1
  %gt128 = icmp ugt i32 %tpos, 128
  %n_raw = select i1 %gt128, i32 128, i32 %tpos
  %rs_sub = sub i32 %tpos, 128
  %raw_start = select i1 %gt128, i32 %rs_sub, i32 0
  %rs64 = zext i32 %raw_start to i64
  %rsoff = shl i64 %rs64, 9
  %k_raw = getelementptr inbounds float, ptr addrspace(1) %swa_lin, i64 %rsoff
  %uc_flag = icmp ne i32 %use_comp, 0
  br i1 %uc_flag, label %calc_comp, label %no_comp
calc_comp:
  %hb1  = add i32 %has_pend, %b
  %hb2  = add i32 %hb1, 1
  %inc  = udiv i32 %hb2, %ratio
  %ncb  = add i32 %base_ncomp, %inc
  %need_tk = icmp ugt i32 %ncb, %topk_k
  %ns_c = select i1 %need_tk, i32 %topk_k, i32 %ncb
  %tk64 = zext i32 %topk_k to i64
  %tk_o = mul i64 %b64, %tk64
  %tk_p = getelementptr inbounds i32, ptr addrspace(1) %topk_arr, i64 %tk_o
  br label %init_st
no_comp:
  br label %init_st
init_st:
  %n_sel  = phi i32 [ %ns_c, %calc_comp ], [ 0, %no_comp ]
  %use_tk = phi i1  [ %need_tk, %calc_comp ], [ false, %no_comp ]
  %tk_row = phi ptr addrspace(1) [ %tk_p, %calc_comp ], [ %topk_arr, %no_comp ]
  %tot_kv = add i32 %n_raw, %n_sel
  %m_init = select i1 %is_sp0, float %sink, float -1.000000e+30
  %l_init = select i1 %is_sp0, float 1.000000e+00, float 0.000000e+00
  %ns_m1  = sub i32 %n_splits, 1
  %tk_p1  = add i32 %tot_kv, %ns_m1
  %ch     = udiv i32 %tk_p1, %n_splits
  %tb_raw = mul i32 %sp, %ch
  %tb_ok  = icmp ult i32 %tb_raw, %tot_kv
  %t_beg  = select i1 %tb_ok, i32 %tb_raw, i32 %tot_kv
  %te_raw = add i32 %t_beg, %ch
  %te_ok  = icmp ult i32 %te_raw, %tot_kv
  %t_end  = select i1 %te_ok, i32 %te_raw, i32 %tot_kv
  %has_kv = icmp ult i32 %t_beg, %t_end
  br i1 %has_kv, label %kv_loop, label %finalize

kv_loop:
  %t  = phi i32        [ %t_beg, %init_st ], [ %t_next, %kv_loop_end ]
  %m  = phi float      [ %m_init, %init_st ], [ %m_new,  %kv_loop_end ]
  %l  = phi float      [ %l_init, %init_st ], [ %l_new,  %kv_loop_end ]
  %o0 = phi <4 x float> [ zeroinitializer, %init_st ], [ %o0_n, %kv_loop_end ]
  %o1 = phi <4 x float> [ zeroinitializer, %init_st ], [ %o1_n, %kv_loop_end ]
  %o2 = phi <4 x float> [ zeroinitializer, %init_st ], [ %o2_n, %kv_loop_end ]
  %o3 = phi <4 x float> [ zeroinitializer, %init_st ], [ %o3_n, %kv_loop_end ]
  %is_raw = icmp ult i32 %t, %n_raw
  br i1 %is_raw, label %ptr_raw, label %ptr_comp
ptr_raw:
  %tr64 = zext i32 %t to i64
  %roff = shl i64 %tr64, 9
  %kr   = getelementptr inbounds float, ptr addrspace(1) %k_raw, i64 %roff
  br label %kv_loop_end
ptr_comp:
  %tc   = sub i32 %t, %n_raw
  br i1 %use_tk, label %pc_tk, label %pc_dir
pc_tk:
  %tc64 = zext i32 %tc to i64
  %ptk  = getelementptr inbounds i32, ptr addrspace(1) %tk_row, i64 %tc64
  %cidt = load i32, ptr addrspace(1) %ptk, align 4
  br label %pc_join
pc_dir:
  br label %pc_join
pc_join:
  %cid   = phi i32 [ %cidt, %pc_tk ], [ %tc, %pc_dir ]
  %cid64 = zext i32 %cid to i64
  %coff  = mul i64 %cid64, 640
  %kc    = getelementptr inbounds float, ptr addrspace(1) %k_comp, i64 %coff
  br label %kv_loop_end
kv_loop_end:
  %kptr = phi ptr addrspace(1) [ %kr, %ptr_raw ], [ %kc, %pc_join ]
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
  %s_sum = call float @w10_wave_sum(float %dot)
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
  %o0a = call <4 x float> @w10_v4_mul_s(<4 x float> %o0, float %alpha)
  %o0_n = call <4 x float> @w10_v4_fma_s(<4 x float> %kv0, float %p, <4 x float> %o0a)
  %o1a = call <4 x float> @w10_v4_mul_s(<4 x float> %o1, float %alpha)
  %o1_n = call <4 x float> @w10_v4_fma_s(<4 x float> %kv1, float %p, <4 x float> %o1a)
  %o2a = call <4 x float> @w10_v4_mul_s(<4 x float> %o2, float %alpha)
  %o2_n = call <4 x float> @w10_v4_fma_s(<4 x float> %kv2, float %p, <4 x float> %o2a)
  %o3a = call <4 x float> @w10_v4_mul_s(<4 x float> %o3, float %alpha)
  %o3_n = call <4 x float> @w10_v4_fma_s(<4 x float> %kv3, float %p, <4 x float> %o3a)
  %t_next = add i32 %t, 1
  %more = icmp ult i32 %t_next, %t_end
  br i1 %more, label %kv_loop, label %finalize

finalize:
  %mf  = phi float       [ %m_init, %init_st ], [ %m_new, %kv_loop_end ]
  %lf  = phi float       [ %l_init, %init_st ], [ %l_new, %kv_loop_end ]
  %of0 = phi <4 x float> [ zeroinitializer, %init_st ], [ %o0_n, %kv_loop_end ]
  %of1 = phi <4 x float> [ zeroinitializer, %init_st ], [ %o1_n, %kv_loop_end ]
  %of2 = phi <4 x float> [ zeroinitializer, %init_st ], [ %o2_n, %kv_loop_end ]
  %of3 = phi <4 x float> [ zeroinitializer, %init_st ], [ %o3_n, %kv_loop_end ]
  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %wr_ml, label %wr_o
wr_ml:
  %ml_o = shl i64 %g64, 1
  %pm   = getelementptr inbounds float, ptr addrspace(1) %part_ml, i64 %ml_o
  %pl   = getelementptr inbounds float, ptr addrspace(1) %pm, i64 1
  store float %mf, ptr addrspace(1) %pm, align 4
  store float %lf, ptr addrspace(1) %pl, align 4
  br label %wr_o
wr_o:
  %po_r = shl i64 %g64, 9
  %po0  = getelementptr inbounds float, ptr addrspace(1) %part_o, i64 %po_r
  %pd0  = getelementptr inbounds float, ptr addrspace(1) %po0, i64 %lane4_64
  %pd1  = getelementptr inbounds float, ptr addrspace(1) %pd0, i64 128
  %pd2  = getelementptr inbounds float, ptr addrspace(1) %pd0, i64 256
  %pd3  = getelementptr inbounds float, ptr addrspace(1) %pd0, i64 384
  store <4 x float> %of0, ptr addrspace(1) %pd0, align 16
  store <4 x float> %of1, ptr addrspace(1) %pd1, align 16
  store <4 x float> %of2, ptr addrspace(1) %pd2, align 16
  store <4 x float> %of3, ptr addrspace(1) %pd3, align 16
  ret void
}

; ----------------------------------------------------------------------------
; ds41_mla_splitk_reduce_w32 — Exact Log-Sum-Exp Reduction across n_splits
; Grid: (B * H) * 128, WG: 128
; ----------------------------------------------------------------------------
define amdgpu_kernel void @ds41_mla_splitk_reduce_w32(
    ptr addrspace(1) noalias readonly %part_ml,
    ptr addrspace(1) noalias readonly %part_o,
    ptr addrspace(1) noalias %out,
    i32 %n_splits) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %g64 = zext i32 %gid to i64
  %ns64 = zext i32 %n_splits to i64
  %d4  = shl i32 %tid, 2
  %d64 = zext i32 %d4 to i64
  %base_s = mul i64 %g64, %ns64
  br label %mloop
mloop:
  %si   = phi i32 [ 0, %entry ], [ %si_n, %mloop ]
  %mmax = phi float [ -1.000000e+30, %entry ], [ %mmax_n, %mloop ]
  %si64 = zext i32 %si to i64
  %sp_i = add i64 %base_s, %si64
  %ml_o = shl i64 %sp_i, 1
  %pm   = getelementptr inbounds float, ptr addrspace(1) %part_ml, i64 %ml_o
  %mv   = load float, ptr addrspace(1) %pm, align 4
  %mmax_n = call float @llvm.maxnum.f32(float %mmax, float %mv)
  %si_n = add i32 %si, 1
  %mmore = icmp ult i32 %si_n, %n_splits
  br i1 %mmore, label %mloop, label %aloop
aloop:
  %ai   = phi i32 [ 0, %mloop ], [ %ai_n, %aloop ]
  %ltot = phi float [ 0.0, %mloop ], [ %ltot_n, %aloop ]
  %otot = phi <4 x float> [ zeroinitializer, %mloop ], [ %otot_n, %aloop ]
  %ai64 = zext i32 %ai to i64
  %ap_i = add i64 %base_s, %ai64
  %aml  = shl i64 %ap_i, 1
  %apm  = getelementptr inbounds float, ptr addrspace(1) %part_ml, i64 %aml
  %apl  = getelementptr inbounds float, ptr addrspace(1) %apm, i64 1
  %amv  = load float, ptr addrspace(1) %apm, align 4
  %alv  = load float, ptr addrspace(1) %apl, align 4
  %hasl = fcmp ogt float %alv, 0.0
  %dm   = fsub float %amv, %mmax_n
  %dml2 = fmul float %dm, 0x3FF7154760000000
  %wraw = call float @llvm.exp2.f32(float %dml2)
  %w    = select i1 %hasl, float %wraw, float 0.0
  %ltot_n = call float @llvm.fma.f32(float %alv, float %w, float %ltot)
  %po_r = shl i64 %ap_i, 9
  %po_i = add i64 %po_r, %d64
  %ppo  = getelementptr inbounds float, ptr addrspace(1) %part_o, i64 %po_i
  %ov   = load <4 x float>, ptr addrspace(1) %ppo, align 16
  %otot_n = call <4 x float> @w10_v4_fma_s(<4 x float> %ov, float %w, <4 x float> %otot)
  %ai_n = add i32 %ai, 1
  %amore = icmp ult i32 %ai_n, %n_splits
  br i1 %amore, label %aloop, label %done
done:
  %invl = fdiv float 1.000000e+00, %ltot_n
  %fin  = call <4 x float> @w10_v4_mul_s(<4 x float> %otot_n, float %invl)
  %oo_r = shl i64 %g64, 9
  %oo_i = add i64 %oo_r, %d64
  %poo  = getelementptr inbounds float, ptr addrspace(1) %out, i64 %oo_i
  store <4 x float> %fin, ptr addrspace(1) %poo, align 16
  ret void
}

; ----------------------------------------------------------------------------
; ds41_moe_down_iq2xxs_lds_f16x_w32 — 16-row/WG On-Chip LDS-LUT MoE Down (iq2xxs)
; ----------------------------------------------------------------------------
@w10_dn_iq2xxs_lds = internal addrspace(3) global [256 x <4 x i32>] undef, align 16
@w10_dn_iq2xxs_ks_lds = internal addrspace(3) global [128 x <4 x i32>] undef, align 16
define amdgpu_kernel void @ds41_moe_down_iq2xxs_lds_f16x_w32(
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
  %tid64 = zext i32 %tid to i64
  %g_src0 = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 22720
  %li_0 = add i64 %tid64, 0
  %gp_0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %g_src0, i64 %li_0
  %gv_0 = load <4 x i32>, ptr addrspace(1) %gp_0, align 16
  %lp_0 = getelementptr inbounds [256 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xxs_lds, i64 0, i64 %li_0
  store <4 x i32> %gv_0, ptr addrspace(3) %lp_0, align 16
  %li_1 = add i64 %tid64, 128
  %gp_1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %g_src0, i64 %li_1
  %gv_1 = load <4 x i32>, ptr addrspace(1) %gp_1, align 16
  %lp_1 = getelementptr inbounds [256 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xxs_lds, i64 0, i64 %li_1
  store <4 x i32> %gv_1, ptr addrspace(3) %lp_1, align 16
  %ks_src = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 67776
  %ksp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_src, i64 %tid64
  %ksv = load <4 x i32>, ptr addrspace(1) %ksp, align 16
  %klp = getelementptr inbounds [128 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xxs_ks_lds, i64 0, i64 %tid64
  store <4 x i32> %ksv, ptr addrspace(3) %klp, align 16
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %nb    = lshr i32 %K, 8
  %nb64  = zext i32 %nb to i64
  %K64   = zext i32 %K to i64
  %row_b = mul i64 %nb64, 66
  %ib    = lshr i32 %lane, 2
  %l     = and i32 %lane, 3
  %x_lane_off = shl i32 %lane, 3
  %x_off64 = zext i32 %x_lane_off to i64
  %nb_even = and i32 %nb, -2
  %has2  = icmp ugt i32 %nb_even, 0
  %has_t = icmp ult i32 %nb_even, %nb
  %has_e = icmp ugt i32 %n_exp, 0
  %is0   = icmp eq i32 %lane, 0
  %da    = icmp ne i32 %add_flag, 0
  %ib8     = shl i32 %ib, 3
  %qs_bo0  = add i32 2, %ib8
  %qs_bo64 = zext i32 %qs_bo0 to i64
  %sg_bo   = add i32 %qs_bo0, 4
  %sg_bo64 = zext i32 %sg_bo to i64
  %g_sh    = shl i32 %l, 3
  %sig_sh  = mul i32 %l, 7
  %wg_r0 = shl i32 %gid, 4
  %w_r0  = add i32 %wg_r0, %wave
  br label %rloop

rloop:
  %ri  = phi i32 [ 0, %entry ], [ %ri_n, %r_next ]
  %rs4 = shl i32 %ri, 2
  %row = add i32 %w_r0, %rs4
  %rok = icmp ult i32 %row, %M
  br i1 %rok, label %rprep, label %r_next

rprep:
  %row64 = zext i32 %row to i64
  %w_row = mul i64 %row64, %row_b
  br i1 %has_e, label %eloop, label %reduce

eloop:
  %ei   = phi i32 [ 0, %rprep ], [ %ei_n, %e_done ]
  %tot  = phi float [ 0.0, %rprep ], [ %tot_n, %e_done ]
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
  %xraw_b0 = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xh_b0   = bitcast <4 x i32> %xraw_b0 to <8 x half>
  %qsh_b0  = lshr i32 %q32_b0, %g_sh
  %qi_b0   = and i32 %qsh_b0, 255
  %qi64_b0 = zext i32 %qi_b0 to i64
  %pg_b0   = getelementptr inbounds [256 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xxs_lds, i64 0, i64 %qi64_b0
  %graw_b0 = load <4 x i32>, ptr addrspace(3) %pg_b0, align 16
  %sir_b0  = lshr i32 %s32_b0, %sig_sh
  %si_b0   = and i32 %sir_b0, 127
  %si64_b0 = zext i32 %si_b0 to i64
  %ps_b0   = getelementptr inbounds [128 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xxs_ks_lds, i64 0, i64 %si64_b0
  %sm_b0   = load <4 x i32>, ptr addrspace(3) %ps_b0, align 16
  %gs_b0   = xor <4 x i32> %graw_b0, %sm_b0
  %gh_b0   = bitcast <4 x i32> %gs_b0 to <8 x half>
  %scr_b0  = lshr i32 %s32_b0, 28
  %scf_b0  = uitofp i32 %scr_b0 to float
  %sch_b0  = fadd float %scf_b0, 5.000000e-01
  %dba_b0  = fmul float %d_b0, %sch_b0
  %sc_b0   = fmul float %dba_b0, 2.500000e-01
  %dq_b0   = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0, float 0.0)
  %acc2_0   = call float @llvm.fma.f32(float %sc_b0, float %dq_b0, float %acc2)
  %d_b1    = call float @w4_load_f16(ptr addrspace(1) %blk1)
  %pqs_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qs_bo64
  %q32_b1  = load i32, ptr addrspace(1) %pqs_b1, align 2
  %psg_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %sg_bo64
  %s32_b1  = load i32, ptr addrspace(1) %psg_b1, align 2
  %xraw_b1 = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %xh_b1   = bitcast <4 x i32> %xraw_b1 to <8 x half>
  %qsh_b1  = lshr i32 %q32_b1, %g_sh
  %qi_b1   = and i32 %qsh_b1, 255
  %qi64_b1 = zext i32 %qi_b1 to i64
  %pg_b1   = getelementptr inbounds [256 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xxs_lds, i64 0, i64 %qi64_b1
  %graw_b1 = load <4 x i32>, ptr addrspace(3) %pg_b1, align 16
  %sir_b1  = lshr i32 %s32_b1, %sig_sh
  %si_b1   = and i32 %sir_b1, 127
  %si64_b1 = zext i32 %si_b1 to i64
  %ps_b1   = getelementptr inbounds [128 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xxs_ks_lds, i64 0, i64 %si64_b1
  %sm_b1   = load <4 x i32>, ptr addrspace(3) %ps_b1, align 16
  %gs_b1   = xor <4 x i32> %graw_b1, %sm_b1
  %gh_b1   = bitcast <4 x i32> %gs_b1 to <8 x half>
  %scr_b1  = lshr i32 %s32_b1, 28
  %scf_b1  = uitofp i32 %scr_b1 to float
  %sch_b1  = fadd float %scf_b1, 5.000000e-01
  %dba_b1  = fmul float %d_b1, %sch_b1
  %sc_b1   = fmul float %dba_b1, 2.500000e-01
  %dq_b1   = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1, float 0.0)
  %acc2_n   = call float @llvm.fma.f32(float %sc_b1, float %dq_b1, float %acc2_0)
  %bi2_n = add i32 %bi2, 2
  %more2 = icmp ult i32 %bi2_n, %nb_even
  br i1 %more2, label %kloop2, label %kchk_t

kchk_t:
  %acc_t = phi float [ 0.0, %eloop ], [ %acc2_n, %kloop2 ]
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
  %xraw_bt = load <4 x i32>, ptr addrspace(1) %pxt, align 16
  %xh_bt   = bitcast <4 x i32> %xraw_bt to <8 x half>
  %qsh_bt  = lshr i32 %q32_bt, %g_sh
  %qi_bt   = and i32 %qsh_bt, 255
  %qi64_bt = zext i32 %qi_bt to i64
  %pg_bt   = getelementptr inbounds [256 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xxs_lds, i64 0, i64 %qi64_bt
  %graw_bt = load <4 x i32>, ptr addrspace(3) %pg_bt, align 16
  %sir_bt  = lshr i32 %s32_bt, %sig_sh
  %si_bt   = and i32 %sir_bt, 127
  %si64_bt = zext i32 %si_bt to i64
  %ps_bt   = getelementptr inbounds [128 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xxs_ks_lds, i64 0, i64 %si64_bt
  %sm_bt   = load <4 x i32>, ptr addrspace(3) %ps_bt, align 16
  %gs_bt   = xor <4 x i32> %graw_bt, %sm_bt
  %gh_bt   = bitcast <4 x i32> %gs_bt to <8 x half>
  %scr_bt  = lshr i32 %s32_bt, 28
  %scf_bt  = uitofp i32 %scr_bt to float
  %sch_bt  = fadd float %scf_bt, 5.000000e-01
  %dba_bt  = fmul float %d_bt, %sch_bt
  %sc_bt   = fmul float %dba_bt, 2.500000e-01
  %dq_bt   = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_bt, float 0.0)
  %acc_tf   = call float @llvm.fma.f32(float %sc_bt, float %dq_bt, float %acc_t)
  br label %e_done

e_done:
  %acc_e = phi float [ %acc_t, %kchk_t ], [ %acc_tf, %ktail ]
  %tot_n = call float @llvm.fma.f32(float %we, float %acc_e, float %tot)
  %ei_n  = add i32 %ei, 1
  %emore = icmp ult i32 %ei_n, %n_exp
  br i1 %emore, label %eloop, label %reduce

reduce:
  %fin = phi float [ 0.0, %rprep ], [ %tot_n, %e_done ]
  %sum = call float @w10_wave_sum(float %fin)
  br i1 %is0, label %store, label %r_next
store:
  %py = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  br i1 %da, label %sa, label %ss
sa:
  %ov = load float, ptr addrspace(1) %py, align 4
  %av = fadd float %ov, %sum
  store float %av, ptr addrspace(1) %py, align 4
  br label %r_next
ss:
  store float %sum, ptr addrspace(1) %py, align 4
  br label %r_next

r_next:
  %ri_n  = add i32 %ri, 1
  %rmore = icmp ult i32 %ri_n, 4
  br i1 %rmore, label %rloop, label %exit
exit:
  ret void
}

; ----------------------------------------------------------------------------
; ds41_moe_down_iq2xs_lds_f16x_w32 — 16-row/WG On-Chip LDS-LUT MoE Down (iq2xs)
; ----------------------------------------------------------------------------
@w10_dn_iq2xs_lds = internal addrspace(3) global [512 x <4 x i32>] undef, align 16
@w10_dn_iq2xs_ks_lds = internal addrspace(3) global [128 x <4 x i32>] undef, align 16
define amdgpu_kernel void @ds41_moe_down_iq2xs_lds_f16x_w32(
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
  %tid64 = zext i32 %tid to i64
  %g_src0 = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 26816
  %li_0 = add i64 %tid64, 0
  %gp_0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %g_src0, i64 %li_0
  %gv_0 = load <4 x i32>, ptr addrspace(1) %gp_0, align 16
  %lp_0 = getelementptr inbounds [512 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xs_lds, i64 0, i64 %li_0
  store <4 x i32> %gv_0, ptr addrspace(3) %lp_0, align 16
  %li_1 = add i64 %tid64, 128
  %gp_1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %g_src0, i64 %li_1
  %gv_1 = load <4 x i32>, ptr addrspace(1) %gp_1, align 16
  %lp_1 = getelementptr inbounds [512 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xs_lds, i64 0, i64 %li_1
  store <4 x i32> %gv_1, ptr addrspace(3) %lp_1, align 16
  %li_2 = add i64 %tid64, 256
  %gp_2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %g_src0, i64 %li_2
  %gv_2 = load <4 x i32>, ptr addrspace(1) %gp_2, align 16
  %lp_2 = getelementptr inbounds [512 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xs_lds, i64 0, i64 %li_2
  store <4 x i32> %gv_2, ptr addrspace(3) %lp_2, align 16
  %li_3 = add i64 %tid64, 384
  %gp_3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %g_src0, i64 %li_3
  %gv_3 = load <4 x i32>, ptr addrspace(1) %gp_3, align 16
  %lp_3 = getelementptr inbounds [512 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xs_lds, i64 0, i64 %li_3
  store <4 x i32> %gv_3, ptr addrspace(3) %lp_3, align 16
  %ks_src = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 67776
  %ksp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_src, i64 %tid64
  %ksv = load <4 x i32>, ptr addrspace(1) %ksp, align 16
  %klp = getelementptr inbounds [128 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xs_ks_lds, i64 0, i64 %tid64
  store <4 x i32> %ksv, ptr addrspace(3) %klp, align 16
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %nb    = lshr i32 %K, 8
  %nb64  = zext i32 %nb to i64
  %K64   = zext i32 %K to i64
  %row_b = mul i64 %nb64, 74
  %ib    = lshr i32 %lane, 2
  %l     = and i32 %lane, 3
  %x_lane_off = shl i32 %lane, 3
  %x_off64 = zext i32 %x_lane_off to i64
  %nb_even = and i32 %nb, -2
  %has2  = icmp ugt i32 %nb_even, 0
  %has_t = icmp ult i32 %nb_even, %nb
  %has_e = icmp ugt i32 %n_exp, 0
  %is0   = icmp eq i32 %lane, 0
  %da    = icmp ne i32 %add_flag, 0
  %l2      = shl i32 %l, 1
  %ib8     = shl i32 %ib, 3
  %qs_bo0  = add i32 2, %ib8
  %qs_bo   = add i32 %qs_bo0, %l2
  %qs_bo64 = zext i32 %qs_bo to i64
  %sc_bo   = add i32 66, %ib
  %sc_bo64 = zext i32 %sc_bo to i64
  %l_hi    = lshr i32 %l, 1
  %sc_sh   = shl i32 %l_hi, 2
  %wg_r0 = shl i32 %gid, 4
  %w_r0  = add i32 %wg_r0, %wave
  br label %rloop

rloop:
  %ri  = phi i32 [ 0, %entry ], [ %ri_n, %r_next ]
  %rs4 = shl i32 %ri, 2
  %row = add i32 %w_r0, %rs4
  %rok = icmp ult i32 %row, %M
  br i1 %rok, label %rprep, label %r_next

rprep:
  %row64 = zext i32 %row to i64
  %w_row = mul i64 %row64, %row_b
  br i1 %has_e, label %eloop, label %reduce

eloop:
  %ei   = phi i32 [ 0, %rprep ], [ %ei_n, %e_done ]
  %tot  = phi float [ 0.0, %rprep ], [ %tot_n, %e_done ]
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
  %xraw_b0 = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xh_b0   = bitcast <4 x i32> %xraw_b0 to <8 x half>
  %q32_b0  = zext i16 %q16_b0 to i32
  %gi_b0   = and i32 %q32_b0, 511
  %si_b0   = lshr i32 %q32_b0, 9
  %gi64_b0 = zext i32 %gi_b0 to i64
  %pg_b0   = getelementptr inbounds [512 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xs_lds, i64 0, i64 %gi64_b0
  %graw_b0 = load <4 x i32>, ptr addrspace(3) %pg_b0, align 16
  %si64_b0 = zext i32 %si_b0 to i64
  %ps_b0   = getelementptr inbounds [128 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xs_ks_lds, i64 0, i64 %si64_b0
  %sm_b0   = load <4 x i32>, ptr addrspace(3) %ps_b0, align 16
  %gs_b0   = xor <4 x i32> %graw_b0, %sm_b0
  %gh_b0   = bitcast <4 x i32> %gs_b0 to <8 x half>
  %sc32_b0 = zext i8 %scb_b0 to i32
  %scr_b0  = lshr i32 %sc32_b0, %sc_sh
  %sc4_b0  = and i32 %scr_b0, 15
  %scf_b0  = uitofp i32 %sc4_b0 to float
  %sch_b0  = fadd float %scf_b0, 5.000000e-01
  %dba_b0  = fmul float %d_b0, %sch_b0
  %sc_b0   = fmul float %dba_b0, 2.500000e-01
  %dq_b0   = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0, float 0.0)
  %acc2_0   = call float @llvm.fma.f32(float %sc_b0, float %dq_b0, float %acc2)
  %d_b1    = call float @w4_load_f16(ptr addrspace(1) %blk1)
  %pqs_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qs_bo64
  %q16_b1  = load i16, ptr addrspace(1) %pqs_b1, align 2
  %psc_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %sc_bo64
  %scb_b1  = load i8, ptr addrspace(1) %psc_b1, align 1
  %xraw_b1 = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %xh_b1   = bitcast <4 x i32> %xraw_b1 to <8 x half>
  %q32_b1  = zext i16 %q16_b1 to i32
  %gi_b1   = and i32 %q32_b1, 511
  %si_b1   = lshr i32 %q32_b1, 9
  %gi64_b1 = zext i32 %gi_b1 to i64
  %pg_b1   = getelementptr inbounds [512 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xs_lds, i64 0, i64 %gi64_b1
  %graw_b1 = load <4 x i32>, ptr addrspace(3) %pg_b1, align 16
  %si64_b1 = zext i32 %si_b1 to i64
  %ps_b1   = getelementptr inbounds [128 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xs_ks_lds, i64 0, i64 %si64_b1
  %sm_b1   = load <4 x i32>, ptr addrspace(3) %ps_b1, align 16
  %gs_b1   = xor <4 x i32> %graw_b1, %sm_b1
  %gh_b1   = bitcast <4 x i32> %gs_b1 to <8 x half>
  %sc32_b1 = zext i8 %scb_b1 to i32
  %scr_b1  = lshr i32 %sc32_b1, %sc_sh
  %sc4_b1  = and i32 %scr_b1, 15
  %scf_b1  = uitofp i32 %sc4_b1 to float
  %sch_b1  = fadd float %scf_b1, 5.000000e-01
  %dba_b1  = fmul float %d_b1, %sch_b1
  %sc_b1   = fmul float %dba_b1, 2.500000e-01
  %dq_b1   = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1, float 0.0)
  %acc2_n   = call float @llvm.fma.f32(float %sc_b1, float %dq_b1, float %acc2_0)
  %bi2_n = add i32 %bi2, 2
  %more2 = icmp ult i32 %bi2_n, %nb_even
  br i1 %more2, label %kloop2, label %kchk_t

kchk_t:
  %acc_t = phi float [ 0.0, %eloop ], [ %acc2_n, %kloop2 ]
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
  %xraw_bt = load <4 x i32>, ptr addrspace(1) %pxt, align 16
  %xh_bt   = bitcast <4 x i32> %xraw_bt to <8 x half>
  %q32_bt  = zext i16 %q16_bt to i32
  %gi_bt   = and i32 %q32_bt, 511
  %si_bt   = lshr i32 %q32_bt, 9
  %gi64_bt = zext i32 %gi_bt to i64
  %pg_bt   = getelementptr inbounds [512 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xs_lds, i64 0, i64 %gi64_bt
  %graw_bt = load <4 x i32>, ptr addrspace(3) %pg_bt, align 16
  %si64_bt = zext i32 %si_bt to i64
  %ps_bt   = getelementptr inbounds [128 x <4 x i32>], ptr addrspace(3) @w10_dn_iq2xs_ks_lds, i64 0, i64 %si64_bt
  %sm_bt   = load <4 x i32>, ptr addrspace(3) %ps_bt, align 16
  %gs_bt   = xor <4 x i32> %graw_bt, %sm_bt
  %gh_bt   = bitcast <4 x i32> %gs_bt to <8 x half>
  %sc32_bt = zext i8 %scb_bt to i32
  %scr_bt  = lshr i32 %sc32_bt, %sc_sh
  %sc4_bt  = and i32 %scr_bt, 15
  %scf_bt  = uitofp i32 %sc4_bt to float
  %sch_bt  = fadd float %scf_bt, 5.000000e-01
  %dba_bt  = fmul float %d_bt, %sch_bt
  %sc_bt   = fmul float %dba_bt, 2.500000e-01
  %dq_bt   = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_bt, float 0.0)
  %acc_tf   = call float @llvm.fma.f32(float %sc_bt, float %dq_bt, float %acc_t)
  br label %e_done

e_done:
  %acc_e = phi float [ %acc_t, %kchk_t ], [ %acc_tf, %ktail ]
  %tot_n = call float @llvm.fma.f32(float %we, float %acc_e, float %tot)
  %ei_n  = add i32 %ei, 1
  %emore = icmp ult i32 %ei_n, %n_exp
  br i1 %emore, label %eloop, label %reduce

reduce:
  %fin = phi float [ 0.0, %rprep ], [ %tot_n, %e_done ]
  %sum = call float @w10_wave_sum(float %fin)
  br i1 %is0, label %store, label %r_next
store:
  %py = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  br i1 %da, label %sa, label %ss
sa:
  %ov = load float, ptr addrspace(1) %py, align 4
  %av = fadd float %ov, %sum
  store float %av, ptr addrspace(1) %py, align 4
  br label %r_next
ss:
  store float %sum, ptr addrspace(1) %py, align 4
  br label %r_next

r_next:
  %ri_n  = add i32 %ri, 1
  %rmore = icmp ult i32 %ri_n, 4
  br i1 %rmore, label %rloop, label %exit
exit:
  ret void
}

; ----------------------------------------------------------------------------
; ds41_gemm_q4k_b7_w32 — Native B<=7 Q4_K for DSpark K=6 (zero split reads!)
; ----------------------------------------------------------------------------
define amdgpu_kernel void @ds41_gemm_q4k_b7_w32(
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
  %row_b = mul i64 %nb64, 144
  %w_off = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %sg    = lshr i32 %lane, 3
  %l4    = and i32 %lane, 7
  %lane4 = shl i32 %lane, 2
  %l4_4  = shl i32 %l4, 2
  %qs_bo = add i32 16, %lane4
  %qs_bo64 = zext i32 %qs_bo to i64
  %sg_lo = and i32 %sg, 1
  %sc_sh = shl i32 %sg_lo, 4
  %is_hi_grp = icmp uge i32 %sg, 2
  %sg64k = shl i32 %sg, 6
  %x_l_off = add i32 %sg64k, %l4_4
  %x_l_off64 = zext i32 %x_l_off to i64
  %x_st   = add i64 %K64, 0
  %B_m1 = sub i32 %B, 1
  %b0_ok = icmp ult i32 0, %B
  %b0_cl = select i1 %b0_ok, i32 0, i32 %B_m1
  %b0_64 = zext i32 %b0_cl to i64
  %x0_s0 = mul i64 %b0_64, %x_st
  %x0_of = add i64 %x0_s0, %x_l_off64
  %x0_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x0_of
  %b1_ok = icmp ult i32 1, %B
  %b1_cl = select i1 %b1_ok, i32 1, i32 %B_m1
  %b1_64 = zext i32 %b1_cl to i64
  %x1_s0 = mul i64 %b1_64, %x_st
  %x1_of = add i64 %x1_s0, %x_l_off64
  %x1_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x1_of
  %b2_ok = icmp ult i32 2, %B
  %b2_cl = select i1 %b2_ok, i32 2, i32 %B_m1
  %b2_64 = zext i32 %b2_cl to i64
  %x2_s0 = mul i64 %b2_64, %x_st
  %x2_of = add i64 %x2_s0, %x_l_off64
  %x2_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x2_of
  %b3_ok = icmp ult i32 3, %B
  %b3_cl = select i1 %b3_ok, i32 3, i32 %B_m1
  %b3_64 = zext i32 %b3_cl to i64
  %x3_s0 = mul i64 %b3_64, %x_st
  %x3_of = add i64 %x3_s0, %x_l_off64
  %x3_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x3_of
  %b4_ok = icmp ult i32 4, %B
  %b4_cl = select i1 %b4_ok, i32 4, i32 %B_m1
  %b4_64 = zext i32 %b4_cl to i64
  %x4_s0 = mul i64 %b4_64, %x_st
  %x4_of = add i64 %x4_s0, %x_l_off64
  %x4_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x4_of
  %b5_ok = icmp ult i32 5, %B
  %b5_cl = select i1 %b5_ok, i32 5, i32 %B_m1
  %b5_64 = zext i32 %b5_cl to i64
  %x5_s0 = mul i64 %b5_64, %x_st
  %x5_of = add i64 %x5_s0, %x_l_off64
  %x5_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x5_of
  %b6_ok = icmp ult i32 6, %B
  %b6_cl = select i1 %b6_ok, i32 6, i32 %B_m1
  %b6_64 = zext i32 %b6_cl to i64
  %x6_s0 = mul i64 %b6_64, %x_st
  %x6_of = add i64 %x6_s0, %x_l_off64
  %x6_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x6_of
  br label %bloop

bloop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_f, %bloop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_f, %bloop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_f, %bloop ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_f, %bloop ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_f, %bloop ]
  %a5 = phi float [ 0.0, %prep ], [ %a5_f, %bloop ]
  %a6 = phi float [ 0.0, %prep ], [ %a6_f, %bloop ]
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
  %s0_lo = lshr i32 %sw0, %sc_sh
  %s1_lo = lshr i32 %s0_lo, 8
  %m0_lo = lshr i32 %sw1, %sc_sh
  %m1_lo = lshr i32 %m0_lo, 8
  %s0_a  = and i32 %s0_lo, 63
  %s1_a  = and i32 %s1_lo, 63
  %m0_a  = and i32 %m0_lo, 63
  %m1_a  = and i32 %m1_lo, 63
  %w2_s  = lshr i32 %sw2, %sc_sh
  %w2_s1 = lshr i32 %w2_s, 8
  %a0_lo = and i32 %w2_s, 15
  %a1_lo = and i32 %w2_s1, 15
  %b0_lo = lshr i32 %w2_s, 4
  %b0_m  = and i32 %b0_lo, 15
  %b1_lo = lshr i32 %w2_s1, 4
  %b1_m  = and i32 %b1_lo, 15
  %s0_h  = lshr i32 %s0_lo, 2
  %s0_hm = and i32 %s0_h, 48
  %s1_h  = lshr i32 %s1_lo, 2
  %s1_hm = and i32 %s1_h, 48
  %m0_h  = lshr i32 %m0_lo, 2
  %m0_hm = and i32 %m0_h, 48
  %m1_h  = lshr i32 %m1_lo, 2
  %m1_hm = and i32 %m1_h, 48
  %s0_hi = or i32 %a0_lo, %s0_hm
  %s1_hi = or i32 %a1_lo, %s1_hm
  %m0_hi = or i32 %b0_m, %m0_hm
  %m1_hi = or i32 %b1_m, %m1_hm
  %sc0i  = select i1 %is_hi_grp, i32 %s0_hi, i32 %s0_a
  %sc1i  = select i1 %is_hi_grp, i32 %s1_hi, i32 %s1_a
  %mn0i  = select i1 %is_hi_grp, i32 %m0_hi, i32 %m0_a
  %mn1i  = select i1 %is_hi_grp, i32 %m1_hi, i32 %m1_a
  %sc0f  = uitofp i32 %sc0i to float
  %sc1f  = uitofp i32 %sc1i to float
  %mn0f  = uitofp i32 %mn0i to float
  %mn1f  = uitofp i32 %mn1i to float
  %d0    = fmul float %d, %sc0f
  %d1    = fmul float %d, %sc1f
  %nm0   = fneg float %mn0f
  %nm1   = fneg float %mn1f
  %m0    = fmul float %dmin, %nm0
  %m1    = fmul float %dmin, %nm1
  %nlo0 = and i32 %qsw, 15
  %shi0 = lshr i32 %qsw, 4
  %nhi0 = and i32 %shi0, 15
  %flo0 = uitofp i32 %nlo0 to float
  %fhi0 = uitofp i32 %nhi0 to float
  %wlo0 = call float @llvm.fma.f32(float %flo0, float %d0, float %m0)
  %whi0 = call float @llvm.fma.f32(float %fhi0, float %d1, float %m1)
  %slo1 = lshr i32 %qsw, 8
  %nlo1 = and i32 %slo1, 15
  %shi1 = lshr i32 %qsw, 12
  %nhi1 = and i32 %shi1, 15
  %flo1 = uitofp i32 %nlo1 to float
  %fhi1 = uitofp i32 %nhi1 to float
  %wlo1 = call float @llvm.fma.f32(float %flo1, float %d0, float %m0)
  %whi1 = call float @llvm.fma.f32(float %fhi1, float %d1, float %m1)
  %slo2 = lshr i32 %qsw, 16
  %nlo2 = and i32 %slo2, 15
  %shi2 = lshr i32 %qsw, 20
  %nhi2 = and i32 %shi2, 15
  %flo2 = uitofp i32 %nlo2 to float
  %fhi2 = uitofp i32 %nhi2 to float
  %wlo2 = call float @llvm.fma.f32(float %flo2, float %d0, float %m0)
  %whi2 = call float @llvm.fma.f32(float %fhi2, float %d1, float %m1)
  %slo3 = lshr i32 %qsw, 24
  %nlo3 = and i32 %slo3, 15
  %shi3 = lshr i32 %qsw, 28
  %nhi3 = and i32 %shi3, 15
  %flo3 = uitofp i32 %nlo3 to float
  %fhi3 = uitofp i32 %nhi3 to float
  %wlo3 = call float @llvm.fma.f32(float %flo3, float %d0, float %m0)
  %whi3 = call float @llvm.fma.f32(float %fhi3, float %d1, float %m1)
  %kb64 = shl i64 %bi64, 8
  %kb_hi = add i64 %kb64, 32
  %pxlo_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %kb64
  %pxhi_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %kb_hi
  %vlo_0  = load <4 x float>, ptr addrspace(1) %pxlo_0, align 16
  %vhi_0  = load <4 x float>, ptr addrspace(1) %pxhi_0, align 16
  %xlo_0_0 = extractelement <4 x float> %vlo_0, i32 0
  %p_0_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_0_0, float %a0)
  %xhi_0_0 = extractelement <4 x float> %vhi_0, i32 0
  %p_0_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_0_0, float %p_0_lo0)
  %xlo_0_1 = extractelement <4 x float> %vlo_0, i32 1
  %p_0_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_0_1, float %p_0_hi0)
  %xhi_0_1 = extractelement <4 x float> %vhi_0, i32 1
  %p_0_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_0_1, float %p_0_lo1)
  %xlo_0_2 = extractelement <4 x float> %vlo_0, i32 2
  %p_0_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_0_2, float %p_0_hi1)
  %xhi_0_2 = extractelement <4 x float> %vhi_0, i32 2
  %p_0_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_0_2, float %p_0_lo2)
  %xlo_0_3 = extractelement <4 x float> %vlo_0, i32 3
  %p_0_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_0_3, float %p_0_hi2)
  %xhi_0_3 = extractelement <4 x float> %vhi_0, i32 3
  %a0_f = call float @llvm.fma.f32(float %whi3, float %xhi_0_3, float %p_0_lo3)
  %pxlo_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %kb64
  %pxhi_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %kb_hi
  %vlo_1  = load <4 x float>, ptr addrspace(1) %pxlo_1, align 16
  %vhi_1  = load <4 x float>, ptr addrspace(1) %pxhi_1, align 16
  %xlo_1_0 = extractelement <4 x float> %vlo_1, i32 0
  %p_1_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_1_0, float %a1)
  %xhi_1_0 = extractelement <4 x float> %vhi_1, i32 0
  %p_1_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_1_0, float %p_1_lo0)
  %xlo_1_1 = extractelement <4 x float> %vlo_1, i32 1
  %p_1_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_1_1, float %p_1_hi0)
  %xhi_1_1 = extractelement <4 x float> %vhi_1, i32 1
  %p_1_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_1_1, float %p_1_lo1)
  %xlo_1_2 = extractelement <4 x float> %vlo_1, i32 2
  %p_1_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_1_2, float %p_1_hi1)
  %xhi_1_2 = extractelement <4 x float> %vhi_1, i32 2
  %p_1_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_1_2, float %p_1_lo2)
  %xlo_1_3 = extractelement <4 x float> %vlo_1, i32 3
  %p_1_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_1_3, float %p_1_hi2)
  %xhi_1_3 = extractelement <4 x float> %vhi_1, i32 3
  %a1_f = call float @llvm.fma.f32(float %whi3, float %xhi_1_3, float %p_1_lo3)
  %pxlo_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %kb64
  %pxhi_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %kb_hi
  %vlo_2  = load <4 x float>, ptr addrspace(1) %pxlo_2, align 16
  %vhi_2  = load <4 x float>, ptr addrspace(1) %pxhi_2, align 16
  %xlo_2_0 = extractelement <4 x float> %vlo_2, i32 0
  %p_2_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_2_0, float %a2)
  %xhi_2_0 = extractelement <4 x float> %vhi_2, i32 0
  %p_2_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_2_0, float %p_2_lo0)
  %xlo_2_1 = extractelement <4 x float> %vlo_2, i32 1
  %p_2_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_2_1, float %p_2_hi0)
  %xhi_2_1 = extractelement <4 x float> %vhi_2, i32 1
  %p_2_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_2_1, float %p_2_lo1)
  %xlo_2_2 = extractelement <4 x float> %vlo_2, i32 2
  %p_2_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_2_2, float %p_2_hi1)
  %xhi_2_2 = extractelement <4 x float> %vhi_2, i32 2
  %p_2_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_2_2, float %p_2_lo2)
  %xlo_2_3 = extractelement <4 x float> %vlo_2, i32 3
  %p_2_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_2_3, float %p_2_hi2)
  %xhi_2_3 = extractelement <4 x float> %vhi_2, i32 3
  %a2_f = call float @llvm.fma.f32(float %whi3, float %xhi_2_3, float %p_2_lo3)
  %pxlo_3 = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %kb64
  %pxhi_3 = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %kb_hi
  %vlo_3  = load <4 x float>, ptr addrspace(1) %pxlo_3, align 16
  %vhi_3  = load <4 x float>, ptr addrspace(1) %pxhi_3, align 16
  %xlo_3_0 = extractelement <4 x float> %vlo_3, i32 0
  %p_3_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_3_0, float %a3)
  %xhi_3_0 = extractelement <4 x float> %vhi_3, i32 0
  %p_3_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_3_0, float %p_3_lo0)
  %xlo_3_1 = extractelement <4 x float> %vlo_3, i32 1
  %p_3_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_3_1, float %p_3_hi0)
  %xhi_3_1 = extractelement <4 x float> %vhi_3, i32 1
  %p_3_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_3_1, float %p_3_lo1)
  %xlo_3_2 = extractelement <4 x float> %vlo_3, i32 2
  %p_3_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_3_2, float %p_3_hi1)
  %xhi_3_2 = extractelement <4 x float> %vhi_3, i32 2
  %p_3_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_3_2, float %p_3_lo2)
  %xlo_3_3 = extractelement <4 x float> %vlo_3, i32 3
  %p_3_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_3_3, float %p_3_hi2)
  %xhi_3_3 = extractelement <4 x float> %vhi_3, i32 3
  %a3_f = call float @llvm.fma.f32(float %whi3, float %xhi_3_3, float %p_3_lo3)
  %pxlo_4 = getelementptr inbounds float, ptr addrspace(1) %x4_base, i64 %kb64
  %pxhi_4 = getelementptr inbounds float, ptr addrspace(1) %x4_base, i64 %kb_hi
  %vlo_4  = load <4 x float>, ptr addrspace(1) %pxlo_4, align 16
  %vhi_4  = load <4 x float>, ptr addrspace(1) %pxhi_4, align 16
  %xlo_4_0 = extractelement <4 x float> %vlo_4, i32 0
  %p_4_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_4_0, float %a4)
  %xhi_4_0 = extractelement <4 x float> %vhi_4, i32 0
  %p_4_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_4_0, float %p_4_lo0)
  %xlo_4_1 = extractelement <4 x float> %vlo_4, i32 1
  %p_4_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_4_1, float %p_4_hi0)
  %xhi_4_1 = extractelement <4 x float> %vhi_4, i32 1
  %p_4_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_4_1, float %p_4_lo1)
  %xlo_4_2 = extractelement <4 x float> %vlo_4, i32 2
  %p_4_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_4_2, float %p_4_hi1)
  %xhi_4_2 = extractelement <4 x float> %vhi_4, i32 2
  %p_4_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_4_2, float %p_4_lo2)
  %xlo_4_3 = extractelement <4 x float> %vlo_4, i32 3
  %p_4_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_4_3, float %p_4_hi2)
  %xhi_4_3 = extractelement <4 x float> %vhi_4, i32 3
  %a4_f = call float @llvm.fma.f32(float %whi3, float %xhi_4_3, float %p_4_lo3)
  %pxlo_5 = getelementptr inbounds float, ptr addrspace(1) %x5_base, i64 %kb64
  %pxhi_5 = getelementptr inbounds float, ptr addrspace(1) %x5_base, i64 %kb_hi
  %vlo_5  = load <4 x float>, ptr addrspace(1) %pxlo_5, align 16
  %vhi_5  = load <4 x float>, ptr addrspace(1) %pxhi_5, align 16
  %xlo_5_0 = extractelement <4 x float> %vlo_5, i32 0
  %p_5_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_5_0, float %a5)
  %xhi_5_0 = extractelement <4 x float> %vhi_5, i32 0
  %p_5_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_5_0, float %p_5_lo0)
  %xlo_5_1 = extractelement <4 x float> %vlo_5, i32 1
  %p_5_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_5_1, float %p_5_hi0)
  %xhi_5_1 = extractelement <4 x float> %vhi_5, i32 1
  %p_5_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_5_1, float %p_5_lo1)
  %xlo_5_2 = extractelement <4 x float> %vlo_5, i32 2
  %p_5_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_5_2, float %p_5_hi1)
  %xhi_5_2 = extractelement <4 x float> %vhi_5, i32 2
  %p_5_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_5_2, float %p_5_lo2)
  %xlo_5_3 = extractelement <4 x float> %vlo_5, i32 3
  %p_5_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_5_3, float %p_5_hi2)
  %xhi_5_3 = extractelement <4 x float> %vhi_5, i32 3
  %a5_f = call float @llvm.fma.f32(float %whi3, float %xhi_5_3, float %p_5_lo3)
  %pxlo_6 = getelementptr inbounds float, ptr addrspace(1) %x6_base, i64 %kb64
  %pxhi_6 = getelementptr inbounds float, ptr addrspace(1) %x6_base, i64 %kb_hi
  %vlo_6  = load <4 x float>, ptr addrspace(1) %pxlo_6, align 16
  %vhi_6  = load <4 x float>, ptr addrspace(1) %pxhi_6, align 16
  %xlo_6_0 = extractelement <4 x float> %vlo_6, i32 0
  %p_6_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_6_0, float %a6)
  %xhi_6_0 = extractelement <4 x float> %vhi_6, i32 0
  %p_6_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_6_0, float %p_6_lo0)
  %xlo_6_1 = extractelement <4 x float> %vlo_6, i32 1
  %p_6_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_6_1, float %p_6_hi0)
  %xhi_6_1 = extractelement <4 x float> %vhi_6, i32 1
  %p_6_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_6_1, float %p_6_lo1)
  %xlo_6_2 = extractelement <4 x float> %vlo_6, i32 2
  %p_6_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_6_2, float %p_6_hi1)
  %xhi_6_2 = extractelement <4 x float> %vhi_6, i32 2
  %p_6_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_6_2, float %p_6_lo2)
  %xlo_6_3 = extractelement <4 x float> %vlo_6, i32 3
  %p_6_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_6_3, float %p_6_hi2)
  %xhi_6_3 = extractelement <4 x float> %vhi_6, i32 3
  %a6_f = call float @llvm.fma.f32(float %whi3, float %xhi_6_3, float %p_6_lo3)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %reduce

reduce:
  %sum0 = call float @w10_wave_sum(float %a0_f)
  %sum1 = call float @w10_wave_sum(float %a1_f)
  %sum2 = call float @w10_wave_sum(float %a2_f)
  %sum3 = call float @w10_wave_sum(float %a3_f)
  %sum4 = call float @w10_wave_sum(float %a4_f)
  %sum5 = call float @w10_wave_sum(float %a5_f)
  %sum6 = call float @w10_wave_sum(float %a6_f)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit
store:
  %da = icmp ne i32 %add_flag, 0
  br i1 %b0_ok, label %st_0, label %sn_0
st_0:
  %sc_0 = fmul float %sum0, %scale
  %yo_0 = mul i64 0, %M64
  %yi_0 = add i64 %yo_0, %row64
  %py_0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0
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
; ds41_gemm_q4k_grp_b7_w32 — Native B<=7 Q4_K for DSpark K=6 (zero split reads!)
; ----------------------------------------------------------------------------
define amdgpu_kernel void @ds41_gemm_q4k_grp_b7_w32(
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
  %row_b = mul i64 %nb64, 144
  %w_off = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %sg    = lshr i32 %lane, 3
  %l4    = and i32 %lane, 7
  %lane4 = shl i32 %lane, 2
  %l4_4  = shl i32 %l4, 2
  %qs_bo = add i32 16, %lane4
  %qs_bo64 = zext i32 %qs_bo to i64
  %sg_lo = and i32 %sg, 1
  %sc_sh = shl i32 %sg_lo, 4
  %is_hi_grp = icmp uge i32 %sg, 2
  %sg64k = shl i32 %sg, 6
  %x_l_off = add i32 %sg64k, %l4_4
  %x_l_off64 = zext i32 %x_l_off to i64
  %g_id   = udiv i32 %row, %M_grp
  %g64    = zext i32 %g_id to i64
  %G64    = zext i32 %G to i64
  %x_st   = mul i64 %G64, %K64
  %g_xoff = mul i64 %g64, %K64
  %B_m1 = sub i32 %B, 1
  %b0_ok = icmp ult i32 0, %B
  %b0_cl = select i1 %b0_ok, i32 0, i32 %B_m1
  %b0_64 = zext i32 %b0_cl to i64
  %x0_s0 = mul i64 %b0_64, %x_st
  %x0_o0 = add i64 %x0_s0, %g_xoff
  %x0_of = add i64 %x0_o0, %x_l_off64
  %x0_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x0_of
  %b1_ok = icmp ult i32 1, %B
  %b1_cl = select i1 %b1_ok, i32 1, i32 %B_m1
  %b1_64 = zext i32 %b1_cl to i64
  %x1_s0 = mul i64 %b1_64, %x_st
  %x1_o0 = add i64 %x1_s0, %g_xoff
  %x1_of = add i64 %x1_o0, %x_l_off64
  %x1_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x1_of
  %b2_ok = icmp ult i32 2, %B
  %b2_cl = select i1 %b2_ok, i32 2, i32 %B_m1
  %b2_64 = zext i32 %b2_cl to i64
  %x2_s0 = mul i64 %b2_64, %x_st
  %x2_o0 = add i64 %x2_s0, %g_xoff
  %x2_of = add i64 %x2_o0, %x_l_off64
  %x2_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x2_of
  %b3_ok = icmp ult i32 3, %B
  %b3_cl = select i1 %b3_ok, i32 3, i32 %B_m1
  %b3_64 = zext i32 %b3_cl to i64
  %x3_s0 = mul i64 %b3_64, %x_st
  %x3_o0 = add i64 %x3_s0, %g_xoff
  %x3_of = add i64 %x3_o0, %x_l_off64
  %x3_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x3_of
  %b4_ok = icmp ult i32 4, %B
  %b4_cl = select i1 %b4_ok, i32 4, i32 %B_m1
  %b4_64 = zext i32 %b4_cl to i64
  %x4_s0 = mul i64 %b4_64, %x_st
  %x4_o0 = add i64 %x4_s0, %g_xoff
  %x4_of = add i64 %x4_o0, %x_l_off64
  %x4_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x4_of
  %b5_ok = icmp ult i32 5, %B
  %b5_cl = select i1 %b5_ok, i32 5, i32 %B_m1
  %b5_64 = zext i32 %b5_cl to i64
  %x5_s0 = mul i64 %b5_64, %x_st
  %x5_o0 = add i64 %x5_s0, %g_xoff
  %x5_of = add i64 %x5_o0, %x_l_off64
  %x5_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x5_of
  %b6_ok = icmp ult i32 6, %B
  %b6_cl = select i1 %b6_ok, i32 6, i32 %B_m1
  %b6_64 = zext i32 %b6_cl to i64
  %x6_s0 = mul i64 %b6_64, %x_st
  %x6_o0 = add i64 %x6_s0, %g_xoff
  %x6_of = add i64 %x6_o0, %x_l_off64
  %x6_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x6_of
  br label %bloop

bloop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_f, %bloop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_f, %bloop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_f, %bloop ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_f, %bloop ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_f, %bloop ]
  %a5 = phi float [ 0.0, %prep ], [ %a5_f, %bloop ]
  %a6 = phi float [ 0.0, %prep ], [ %a6_f, %bloop ]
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
  %s0_lo = lshr i32 %sw0, %sc_sh
  %s1_lo = lshr i32 %s0_lo, 8
  %m0_lo = lshr i32 %sw1, %sc_sh
  %m1_lo = lshr i32 %m0_lo, 8
  %s0_a  = and i32 %s0_lo, 63
  %s1_a  = and i32 %s1_lo, 63
  %m0_a  = and i32 %m0_lo, 63
  %m1_a  = and i32 %m1_lo, 63
  %w2_s  = lshr i32 %sw2, %sc_sh
  %w2_s1 = lshr i32 %w2_s, 8
  %a0_lo = and i32 %w2_s, 15
  %a1_lo = and i32 %w2_s1, 15
  %b0_lo = lshr i32 %w2_s, 4
  %b0_m  = and i32 %b0_lo, 15
  %b1_lo = lshr i32 %w2_s1, 4
  %b1_m  = and i32 %b1_lo, 15
  %s0_h  = lshr i32 %s0_lo, 2
  %s0_hm = and i32 %s0_h, 48
  %s1_h  = lshr i32 %s1_lo, 2
  %s1_hm = and i32 %s1_h, 48
  %m0_h  = lshr i32 %m0_lo, 2
  %m0_hm = and i32 %m0_h, 48
  %m1_h  = lshr i32 %m1_lo, 2
  %m1_hm = and i32 %m1_h, 48
  %s0_hi = or i32 %a0_lo, %s0_hm
  %s1_hi = or i32 %a1_lo, %s1_hm
  %m0_hi = or i32 %b0_m, %m0_hm
  %m1_hi = or i32 %b1_m, %m1_hm
  %sc0i  = select i1 %is_hi_grp, i32 %s0_hi, i32 %s0_a
  %sc1i  = select i1 %is_hi_grp, i32 %s1_hi, i32 %s1_a
  %mn0i  = select i1 %is_hi_grp, i32 %m0_hi, i32 %m0_a
  %mn1i  = select i1 %is_hi_grp, i32 %m1_hi, i32 %m1_a
  %sc0f  = uitofp i32 %sc0i to float
  %sc1f  = uitofp i32 %sc1i to float
  %mn0f  = uitofp i32 %mn0i to float
  %mn1f  = uitofp i32 %mn1i to float
  %d0    = fmul float %d, %sc0f
  %d1    = fmul float %d, %sc1f
  %nm0   = fneg float %mn0f
  %nm1   = fneg float %mn1f
  %m0    = fmul float %dmin, %nm0
  %m1    = fmul float %dmin, %nm1
  %nlo0 = and i32 %qsw, 15
  %shi0 = lshr i32 %qsw, 4
  %nhi0 = and i32 %shi0, 15
  %flo0 = uitofp i32 %nlo0 to float
  %fhi0 = uitofp i32 %nhi0 to float
  %wlo0 = call float @llvm.fma.f32(float %flo0, float %d0, float %m0)
  %whi0 = call float @llvm.fma.f32(float %fhi0, float %d1, float %m1)
  %slo1 = lshr i32 %qsw, 8
  %nlo1 = and i32 %slo1, 15
  %shi1 = lshr i32 %qsw, 12
  %nhi1 = and i32 %shi1, 15
  %flo1 = uitofp i32 %nlo1 to float
  %fhi1 = uitofp i32 %nhi1 to float
  %wlo1 = call float @llvm.fma.f32(float %flo1, float %d0, float %m0)
  %whi1 = call float @llvm.fma.f32(float %fhi1, float %d1, float %m1)
  %slo2 = lshr i32 %qsw, 16
  %nlo2 = and i32 %slo2, 15
  %shi2 = lshr i32 %qsw, 20
  %nhi2 = and i32 %shi2, 15
  %flo2 = uitofp i32 %nlo2 to float
  %fhi2 = uitofp i32 %nhi2 to float
  %wlo2 = call float @llvm.fma.f32(float %flo2, float %d0, float %m0)
  %whi2 = call float @llvm.fma.f32(float %fhi2, float %d1, float %m1)
  %slo3 = lshr i32 %qsw, 24
  %nlo3 = and i32 %slo3, 15
  %shi3 = lshr i32 %qsw, 28
  %nhi3 = and i32 %shi3, 15
  %flo3 = uitofp i32 %nlo3 to float
  %fhi3 = uitofp i32 %nhi3 to float
  %wlo3 = call float @llvm.fma.f32(float %flo3, float %d0, float %m0)
  %whi3 = call float @llvm.fma.f32(float %fhi3, float %d1, float %m1)
  %kb64 = shl i64 %bi64, 8
  %kb_hi = add i64 %kb64, 32
  %pxlo_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %kb64
  %pxhi_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %kb_hi
  %vlo_0  = load <4 x float>, ptr addrspace(1) %pxlo_0, align 16
  %vhi_0  = load <4 x float>, ptr addrspace(1) %pxhi_0, align 16
  %xlo_0_0 = extractelement <4 x float> %vlo_0, i32 0
  %p_0_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_0_0, float %a0)
  %xhi_0_0 = extractelement <4 x float> %vhi_0, i32 0
  %p_0_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_0_0, float %p_0_lo0)
  %xlo_0_1 = extractelement <4 x float> %vlo_0, i32 1
  %p_0_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_0_1, float %p_0_hi0)
  %xhi_0_1 = extractelement <4 x float> %vhi_0, i32 1
  %p_0_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_0_1, float %p_0_lo1)
  %xlo_0_2 = extractelement <4 x float> %vlo_0, i32 2
  %p_0_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_0_2, float %p_0_hi1)
  %xhi_0_2 = extractelement <4 x float> %vhi_0, i32 2
  %p_0_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_0_2, float %p_0_lo2)
  %xlo_0_3 = extractelement <4 x float> %vlo_0, i32 3
  %p_0_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_0_3, float %p_0_hi2)
  %xhi_0_3 = extractelement <4 x float> %vhi_0, i32 3
  %a0_f = call float @llvm.fma.f32(float %whi3, float %xhi_0_3, float %p_0_lo3)
  %pxlo_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %kb64
  %pxhi_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %kb_hi
  %vlo_1  = load <4 x float>, ptr addrspace(1) %pxlo_1, align 16
  %vhi_1  = load <4 x float>, ptr addrspace(1) %pxhi_1, align 16
  %xlo_1_0 = extractelement <4 x float> %vlo_1, i32 0
  %p_1_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_1_0, float %a1)
  %xhi_1_0 = extractelement <4 x float> %vhi_1, i32 0
  %p_1_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_1_0, float %p_1_lo0)
  %xlo_1_1 = extractelement <4 x float> %vlo_1, i32 1
  %p_1_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_1_1, float %p_1_hi0)
  %xhi_1_1 = extractelement <4 x float> %vhi_1, i32 1
  %p_1_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_1_1, float %p_1_lo1)
  %xlo_1_2 = extractelement <4 x float> %vlo_1, i32 2
  %p_1_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_1_2, float %p_1_hi1)
  %xhi_1_2 = extractelement <4 x float> %vhi_1, i32 2
  %p_1_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_1_2, float %p_1_lo2)
  %xlo_1_3 = extractelement <4 x float> %vlo_1, i32 3
  %p_1_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_1_3, float %p_1_hi2)
  %xhi_1_3 = extractelement <4 x float> %vhi_1, i32 3
  %a1_f = call float @llvm.fma.f32(float %whi3, float %xhi_1_3, float %p_1_lo3)
  %pxlo_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %kb64
  %pxhi_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %kb_hi
  %vlo_2  = load <4 x float>, ptr addrspace(1) %pxlo_2, align 16
  %vhi_2  = load <4 x float>, ptr addrspace(1) %pxhi_2, align 16
  %xlo_2_0 = extractelement <4 x float> %vlo_2, i32 0
  %p_2_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_2_0, float %a2)
  %xhi_2_0 = extractelement <4 x float> %vhi_2, i32 0
  %p_2_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_2_0, float %p_2_lo0)
  %xlo_2_1 = extractelement <4 x float> %vlo_2, i32 1
  %p_2_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_2_1, float %p_2_hi0)
  %xhi_2_1 = extractelement <4 x float> %vhi_2, i32 1
  %p_2_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_2_1, float %p_2_lo1)
  %xlo_2_2 = extractelement <4 x float> %vlo_2, i32 2
  %p_2_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_2_2, float %p_2_hi1)
  %xhi_2_2 = extractelement <4 x float> %vhi_2, i32 2
  %p_2_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_2_2, float %p_2_lo2)
  %xlo_2_3 = extractelement <4 x float> %vlo_2, i32 3
  %p_2_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_2_3, float %p_2_hi2)
  %xhi_2_3 = extractelement <4 x float> %vhi_2, i32 3
  %a2_f = call float @llvm.fma.f32(float %whi3, float %xhi_2_3, float %p_2_lo3)
  %pxlo_3 = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %kb64
  %pxhi_3 = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %kb_hi
  %vlo_3  = load <4 x float>, ptr addrspace(1) %pxlo_3, align 16
  %vhi_3  = load <4 x float>, ptr addrspace(1) %pxhi_3, align 16
  %xlo_3_0 = extractelement <4 x float> %vlo_3, i32 0
  %p_3_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_3_0, float %a3)
  %xhi_3_0 = extractelement <4 x float> %vhi_3, i32 0
  %p_3_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_3_0, float %p_3_lo0)
  %xlo_3_1 = extractelement <4 x float> %vlo_3, i32 1
  %p_3_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_3_1, float %p_3_hi0)
  %xhi_3_1 = extractelement <4 x float> %vhi_3, i32 1
  %p_3_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_3_1, float %p_3_lo1)
  %xlo_3_2 = extractelement <4 x float> %vlo_3, i32 2
  %p_3_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_3_2, float %p_3_hi1)
  %xhi_3_2 = extractelement <4 x float> %vhi_3, i32 2
  %p_3_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_3_2, float %p_3_lo2)
  %xlo_3_3 = extractelement <4 x float> %vlo_3, i32 3
  %p_3_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_3_3, float %p_3_hi2)
  %xhi_3_3 = extractelement <4 x float> %vhi_3, i32 3
  %a3_f = call float @llvm.fma.f32(float %whi3, float %xhi_3_3, float %p_3_lo3)
  %pxlo_4 = getelementptr inbounds float, ptr addrspace(1) %x4_base, i64 %kb64
  %pxhi_4 = getelementptr inbounds float, ptr addrspace(1) %x4_base, i64 %kb_hi
  %vlo_4  = load <4 x float>, ptr addrspace(1) %pxlo_4, align 16
  %vhi_4  = load <4 x float>, ptr addrspace(1) %pxhi_4, align 16
  %xlo_4_0 = extractelement <4 x float> %vlo_4, i32 0
  %p_4_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_4_0, float %a4)
  %xhi_4_0 = extractelement <4 x float> %vhi_4, i32 0
  %p_4_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_4_0, float %p_4_lo0)
  %xlo_4_1 = extractelement <4 x float> %vlo_4, i32 1
  %p_4_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_4_1, float %p_4_hi0)
  %xhi_4_1 = extractelement <4 x float> %vhi_4, i32 1
  %p_4_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_4_1, float %p_4_lo1)
  %xlo_4_2 = extractelement <4 x float> %vlo_4, i32 2
  %p_4_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_4_2, float %p_4_hi1)
  %xhi_4_2 = extractelement <4 x float> %vhi_4, i32 2
  %p_4_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_4_2, float %p_4_lo2)
  %xlo_4_3 = extractelement <4 x float> %vlo_4, i32 3
  %p_4_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_4_3, float %p_4_hi2)
  %xhi_4_3 = extractelement <4 x float> %vhi_4, i32 3
  %a4_f = call float @llvm.fma.f32(float %whi3, float %xhi_4_3, float %p_4_lo3)
  %pxlo_5 = getelementptr inbounds float, ptr addrspace(1) %x5_base, i64 %kb64
  %pxhi_5 = getelementptr inbounds float, ptr addrspace(1) %x5_base, i64 %kb_hi
  %vlo_5  = load <4 x float>, ptr addrspace(1) %pxlo_5, align 16
  %vhi_5  = load <4 x float>, ptr addrspace(1) %pxhi_5, align 16
  %xlo_5_0 = extractelement <4 x float> %vlo_5, i32 0
  %p_5_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_5_0, float %a5)
  %xhi_5_0 = extractelement <4 x float> %vhi_5, i32 0
  %p_5_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_5_0, float %p_5_lo0)
  %xlo_5_1 = extractelement <4 x float> %vlo_5, i32 1
  %p_5_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_5_1, float %p_5_hi0)
  %xhi_5_1 = extractelement <4 x float> %vhi_5, i32 1
  %p_5_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_5_1, float %p_5_lo1)
  %xlo_5_2 = extractelement <4 x float> %vlo_5, i32 2
  %p_5_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_5_2, float %p_5_hi1)
  %xhi_5_2 = extractelement <4 x float> %vhi_5, i32 2
  %p_5_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_5_2, float %p_5_lo2)
  %xlo_5_3 = extractelement <4 x float> %vlo_5, i32 3
  %p_5_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_5_3, float %p_5_hi2)
  %xhi_5_3 = extractelement <4 x float> %vhi_5, i32 3
  %a5_f = call float @llvm.fma.f32(float %whi3, float %xhi_5_3, float %p_5_lo3)
  %pxlo_6 = getelementptr inbounds float, ptr addrspace(1) %x6_base, i64 %kb64
  %pxhi_6 = getelementptr inbounds float, ptr addrspace(1) %x6_base, i64 %kb_hi
  %vlo_6  = load <4 x float>, ptr addrspace(1) %pxlo_6, align 16
  %vhi_6  = load <4 x float>, ptr addrspace(1) %pxhi_6, align 16
  %xlo_6_0 = extractelement <4 x float> %vlo_6, i32 0
  %p_6_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_6_0, float %a6)
  %xhi_6_0 = extractelement <4 x float> %vhi_6, i32 0
  %p_6_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_6_0, float %p_6_lo0)
  %xlo_6_1 = extractelement <4 x float> %vlo_6, i32 1
  %p_6_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_6_1, float %p_6_hi0)
  %xhi_6_1 = extractelement <4 x float> %vhi_6, i32 1
  %p_6_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_6_1, float %p_6_lo1)
  %xlo_6_2 = extractelement <4 x float> %vlo_6, i32 2
  %p_6_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_6_2, float %p_6_hi1)
  %xhi_6_2 = extractelement <4 x float> %vhi_6, i32 2
  %p_6_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_6_2, float %p_6_lo2)
  %xlo_6_3 = extractelement <4 x float> %vlo_6, i32 3
  %p_6_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_6_3, float %p_6_hi2)
  %xhi_6_3 = extractelement <4 x float> %vhi_6, i32 3
  %a6_f = call float @llvm.fma.f32(float %whi3, float %xhi_6_3, float %p_6_lo3)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %reduce

reduce:
  %sum0 = call float @w10_wave_sum(float %a0_f)
  %sum1 = call float @w10_wave_sum(float %a1_f)
  %sum2 = call float @w10_wave_sum(float %a2_f)
  %sum3 = call float @w10_wave_sum(float %a3_f)
  %sum4 = call float @w10_wave_sum(float %a4_f)
  %sum5 = call float @w10_wave_sum(float %a5_f)
  %sum6 = call float @w10_wave_sum(float %a6_f)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit
store:
  br i1 %b0_ok, label %st_0, label %sn_0
st_0:
  %sc_0 = fmul float %sum0, %scale
  %yo_0 = mul i64 0, %M64
  %yi_0 = add i64 %yo_0, %row64
  %py_0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0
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
; ds41_gemm_d4_gu_swiglu_b5_w32 — Fused JKO_D4 Shared-Expert Gate+Up+SwiGLU (B<=5)
; ----------------------------------------------------------------------------
define amdgpu_kernel void @ds41_gemm_d4_gu_swiglu_b5_w32(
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
  %wg_base = getelementptr inbounds i8, ptr addrspace(1) %Wg, i64 %w_off
  %wu_base = getelementptr inbounds i8, ptr addrspace(1) %Wu, i64 %w_off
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
  %ag0 = phi float [ 0.0, %prep ], [ %ag0_f, %bloop ]
  %au0 = phi float [ 0.0, %prep ], [ %au0_f, %bloop ]
  %ag1 = phi float [ 0.0, %prep ], [ %ag1_f, %bloop ]
  %au1 = phi float [ 0.0, %prep ], [ %au1_f, %bloop ]
  %ag2 = phi float [ 0.0, %prep ], [ %ag2_f, %bloop ]
  %au2 = phi float [ 0.0, %prep ], [ %au2_f, %bloop ]
  %ag3 = phi float [ 0.0, %prep ], [ %ag3_f, %bloop ]
  %au3 = phi float [ 0.0, %prep ], [ %au3_f, %bloop ]
  %ag4 = phi float [ 0.0, %prep ], [ %ag4_f, %bloop ]
  %au4 = phi float [ 0.0, %prep ], [ %au4_f, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 144
  %blkg = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff
  %blku = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %idx_lo = add i64 %kb64, %x_l_lo64
  %idx_hi = add i64 %idx_lo, 32
  %pxlo_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_lo
  %pxhi_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_hi
  %vlo_0  = load <4 x float>, ptr addrspace(1) %pxlo_0, align 16
  %vhi_0  = load <4 x float>, ptr addrspace(1) %pxhi_0, align 16
  %pxlo_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %idx_lo
  %pxhi_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %idx_hi
  %vlo_1  = load <4 x float>, ptr addrspace(1) %pxlo_1, align 16
  %vhi_1  = load <4 x float>, ptr addrspace(1) %pxhi_1, align 16
  %pxlo_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %idx_lo
  %pxhi_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %idx_hi
  %vlo_2  = load <4 x float>, ptr addrspace(1) %pxlo_2, align 16
  %vhi_2  = load <4 x float>, ptr addrspace(1) %pxhi_2, align 16
  %pxlo_3 = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %idx_lo
  %pxhi_3 = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %idx_hi
  %vlo_3  = load <4 x float>, ptr addrspace(1) %pxlo_3, align 16
  %vhi_3  = load <4 x float>, ptr addrspace(1) %pxhi_3, align 16
  %pxlo_4 = getelementptr inbounds float, ptr addrspace(1) %x4_base, i64 %idx_lo
  %pxhi_4 = getelementptr inbounds float, ptr addrspace(1) %x4_base, i64 %idx_hi
  %vlo_4  = load <4 x float>, ptr addrspace(1) %pxlo_4, align 16
  %vhi_4  = load <4 x float>, ptr addrspace(1) %pxhi_4, align 16
  %pdm_g = getelementptr inbounds i8, ptr addrspace(1) %blkg, i64 %dm_off64
  %dm2_g = load <2 x half>, ptr addrspace(1) %pdm_g, align 4
  %dh_g  = extractelement <2 x half> %dm2_g, i32 0
  %mh_g  = extractelement <2 x half> %dm2_g, i32 1
  %df_g  = fpext half %dh_g to float
  %mf_g  = fpext half %mh_g to float
  %pq_g  = getelementptr inbounds i8, ptr addrspace(1) %blkg, i64 %q_off64
  %qw_g  = load i32, ptr addrspace(1) %pq_g, align 4
  %nlo_g0 = and i32 %qw_g, 15
  %shi_g0 = lshr i32 %qw_g, 4
  %nhi_g0 = and i32 %shi_g0, 15
  %flo_g0 = uitofp i32 %nlo_g0 to float
  %fhi_g0 = uitofp i32 %nhi_g0 to float
  %wlo_g0 = call float @llvm.fma.f32(float %flo_g0, float %df_g, float %mf_g)
  %whi_g0 = call float @llvm.fma.f32(float %fhi_g0, float %df_g, float %mf_g)
  %slo_g1 = lshr i32 %qw_g, 8
  %nlo_g1 = and i32 %slo_g1, 15
  %shi_g1 = lshr i32 %qw_g, 12
  %nhi_g1 = and i32 %shi_g1, 15
  %flo_g1 = uitofp i32 %nlo_g1 to float
  %fhi_g1 = uitofp i32 %nhi_g1 to float
  %wlo_g1 = call float @llvm.fma.f32(float %flo_g1, float %df_g, float %mf_g)
  %whi_g1 = call float @llvm.fma.f32(float %fhi_g1, float %df_g, float %mf_g)
  %slo_g2 = lshr i32 %qw_g, 16
  %nlo_g2 = and i32 %slo_g2, 15
  %shi_g2 = lshr i32 %qw_g, 20
  %nhi_g2 = and i32 %shi_g2, 15
  %flo_g2 = uitofp i32 %nlo_g2 to float
  %fhi_g2 = uitofp i32 %nhi_g2 to float
  %wlo_g2 = call float @llvm.fma.f32(float %flo_g2, float %df_g, float %mf_g)
  %whi_g2 = call float @llvm.fma.f32(float %fhi_g2, float %df_g, float %mf_g)
  %slo_g3 = lshr i32 %qw_g, 24
  %nlo_g3 = and i32 %slo_g3, 15
  %shi_g3 = lshr i32 %qw_g, 28
  %nhi_g3 = and i32 %shi_g3, 15
  %flo_g3 = uitofp i32 %nlo_g3 to float
  %fhi_g3 = uitofp i32 %nhi_g3 to float
  %wlo_g3 = call float @llvm.fma.f32(float %flo_g3, float %df_g, float %mf_g)
  %whi_g3 = call float @llvm.fma.f32(float %fhi_g3, float %df_g, float %mf_g)
  %xl_g0_0 = extractelement <4 x float> %vlo_0, i32 0
  %p_g0_lo0 = call float @llvm.fma.f32(float %wlo_g0, float %xl_g0_0, float %ag0)
  %xh_g0_0 = extractelement <4 x float> %vhi_0, i32 0
  %p_g0_hi0 = call float @llvm.fma.f32(float %whi_g0, float %xh_g0_0, float %p_g0_lo0)
  %xl_g0_1 = extractelement <4 x float> %vlo_0, i32 1
  %p_g0_lo1 = call float @llvm.fma.f32(float %wlo_g1, float %xl_g0_1, float %p_g0_hi0)
  %xh_g0_1 = extractelement <4 x float> %vhi_0, i32 1
  %p_g0_hi1 = call float @llvm.fma.f32(float %whi_g1, float %xh_g0_1, float %p_g0_lo1)
  %xl_g0_2 = extractelement <4 x float> %vlo_0, i32 2
  %p_g0_lo2 = call float @llvm.fma.f32(float %wlo_g2, float %xl_g0_2, float %p_g0_hi1)
  %xh_g0_2 = extractelement <4 x float> %vhi_0, i32 2
  %p_g0_hi2 = call float @llvm.fma.f32(float %whi_g2, float %xh_g0_2, float %p_g0_lo2)
  %xl_g0_3 = extractelement <4 x float> %vlo_0, i32 3
  %p_g0_lo3 = call float @llvm.fma.f32(float %wlo_g3, float %xl_g0_3, float %p_g0_hi2)
  %xh_g0_3 = extractelement <4 x float> %vhi_0, i32 3
  %ag0_f = call float @llvm.fma.f32(float %whi_g3, float %xh_g0_3, float %p_g0_lo3)
  %xl_g1_0 = extractelement <4 x float> %vlo_1, i32 0
  %p_g1_lo0 = call float @llvm.fma.f32(float %wlo_g0, float %xl_g1_0, float %ag1)
  %xh_g1_0 = extractelement <4 x float> %vhi_1, i32 0
  %p_g1_hi0 = call float @llvm.fma.f32(float %whi_g0, float %xh_g1_0, float %p_g1_lo0)
  %xl_g1_1 = extractelement <4 x float> %vlo_1, i32 1
  %p_g1_lo1 = call float @llvm.fma.f32(float %wlo_g1, float %xl_g1_1, float %p_g1_hi0)
  %xh_g1_1 = extractelement <4 x float> %vhi_1, i32 1
  %p_g1_hi1 = call float @llvm.fma.f32(float %whi_g1, float %xh_g1_1, float %p_g1_lo1)
  %xl_g1_2 = extractelement <4 x float> %vlo_1, i32 2
  %p_g1_lo2 = call float @llvm.fma.f32(float %wlo_g2, float %xl_g1_2, float %p_g1_hi1)
  %xh_g1_2 = extractelement <4 x float> %vhi_1, i32 2
  %p_g1_hi2 = call float @llvm.fma.f32(float %whi_g2, float %xh_g1_2, float %p_g1_lo2)
  %xl_g1_3 = extractelement <4 x float> %vlo_1, i32 3
  %p_g1_lo3 = call float @llvm.fma.f32(float %wlo_g3, float %xl_g1_3, float %p_g1_hi2)
  %xh_g1_3 = extractelement <4 x float> %vhi_1, i32 3
  %ag1_f = call float @llvm.fma.f32(float %whi_g3, float %xh_g1_3, float %p_g1_lo3)
  %xl_g2_0 = extractelement <4 x float> %vlo_2, i32 0
  %p_g2_lo0 = call float @llvm.fma.f32(float %wlo_g0, float %xl_g2_0, float %ag2)
  %xh_g2_0 = extractelement <4 x float> %vhi_2, i32 0
  %p_g2_hi0 = call float @llvm.fma.f32(float %whi_g0, float %xh_g2_0, float %p_g2_lo0)
  %xl_g2_1 = extractelement <4 x float> %vlo_2, i32 1
  %p_g2_lo1 = call float @llvm.fma.f32(float %wlo_g1, float %xl_g2_1, float %p_g2_hi0)
  %xh_g2_1 = extractelement <4 x float> %vhi_2, i32 1
  %p_g2_hi1 = call float @llvm.fma.f32(float %whi_g1, float %xh_g2_1, float %p_g2_lo1)
  %xl_g2_2 = extractelement <4 x float> %vlo_2, i32 2
  %p_g2_lo2 = call float @llvm.fma.f32(float %wlo_g2, float %xl_g2_2, float %p_g2_hi1)
  %xh_g2_2 = extractelement <4 x float> %vhi_2, i32 2
  %p_g2_hi2 = call float @llvm.fma.f32(float %whi_g2, float %xh_g2_2, float %p_g2_lo2)
  %xl_g2_3 = extractelement <4 x float> %vlo_2, i32 3
  %p_g2_lo3 = call float @llvm.fma.f32(float %wlo_g3, float %xl_g2_3, float %p_g2_hi2)
  %xh_g2_3 = extractelement <4 x float> %vhi_2, i32 3
  %ag2_f = call float @llvm.fma.f32(float %whi_g3, float %xh_g2_3, float %p_g2_lo3)
  %xl_g3_0 = extractelement <4 x float> %vlo_3, i32 0
  %p_g3_lo0 = call float @llvm.fma.f32(float %wlo_g0, float %xl_g3_0, float %ag3)
  %xh_g3_0 = extractelement <4 x float> %vhi_3, i32 0
  %p_g3_hi0 = call float @llvm.fma.f32(float %whi_g0, float %xh_g3_0, float %p_g3_lo0)
  %xl_g3_1 = extractelement <4 x float> %vlo_3, i32 1
  %p_g3_lo1 = call float @llvm.fma.f32(float %wlo_g1, float %xl_g3_1, float %p_g3_hi0)
  %xh_g3_1 = extractelement <4 x float> %vhi_3, i32 1
  %p_g3_hi1 = call float @llvm.fma.f32(float %whi_g1, float %xh_g3_1, float %p_g3_lo1)
  %xl_g3_2 = extractelement <4 x float> %vlo_3, i32 2
  %p_g3_lo2 = call float @llvm.fma.f32(float %wlo_g2, float %xl_g3_2, float %p_g3_hi1)
  %xh_g3_2 = extractelement <4 x float> %vhi_3, i32 2
  %p_g3_hi2 = call float @llvm.fma.f32(float %whi_g2, float %xh_g3_2, float %p_g3_lo2)
  %xl_g3_3 = extractelement <4 x float> %vlo_3, i32 3
  %p_g3_lo3 = call float @llvm.fma.f32(float %wlo_g3, float %xl_g3_3, float %p_g3_hi2)
  %xh_g3_3 = extractelement <4 x float> %vhi_3, i32 3
  %ag3_f = call float @llvm.fma.f32(float %whi_g3, float %xh_g3_3, float %p_g3_lo3)
  %xl_g4_0 = extractelement <4 x float> %vlo_4, i32 0
  %p_g4_lo0 = call float @llvm.fma.f32(float %wlo_g0, float %xl_g4_0, float %ag4)
  %xh_g4_0 = extractelement <4 x float> %vhi_4, i32 0
  %p_g4_hi0 = call float @llvm.fma.f32(float %whi_g0, float %xh_g4_0, float %p_g4_lo0)
  %xl_g4_1 = extractelement <4 x float> %vlo_4, i32 1
  %p_g4_lo1 = call float @llvm.fma.f32(float %wlo_g1, float %xl_g4_1, float %p_g4_hi0)
  %xh_g4_1 = extractelement <4 x float> %vhi_4, i32 1
  %p_g4_hi1 = call float @llvm.fma.f32(float %whi_g1, float %xh_g4_1, float %p_g4_lo1)
  %xl_g4_2 = extractelement <4 x float> %vlo_4, i32 2
  %p_g4_lo2 = call float @llvm.fma.f32(float %wlo_g2, float %xl_g4_2, float %p_g4_hi1)
  %xh_g4_2 = extractelement <4 x float> %vhi_4, i32 2
  %p_g4_hi2 = call float @llvm.fma.f32(float %whi_g2, float %xh_g4_2, float %p_g4_lo2)
  %xl_g4_3 = extractelement <4 x float> %vlo_4, i32 3
  %p_g4_lo3 = call float @llvm.fma.f32(float %wlo_g3, float %xl_g4_3, float %p_g4_hi2)
  %xh_g4_3 = extractelement <4 x float> %vhi_4, i32 3
  %ag4_f = call float @llvm.fma.f32(float %whi_g3, float %xh_g4_3, float %p_g4_lo3)
  %pdm_u = getelementptr inbounds i8, ptr addrspace(1) %blku, i64 %dm_off64
  %dm2_u = load <2 x half>, ptr addrspace(1) %pdm_u, align 4
  %dh_u  = extractelement <2 x half> %dm2_u, i32 0
  %mh_u  = extractelement <2 x half> %dm2_u, i32 1
  %df_u  = fpext half %dh_u to float
  %mf_u  = fpext half %mh_u to float
  %pq_u  = getelementptr inbounds i8, ptr addrspace(1) %blku, i64 %q_off64
  %qw_u  = load i32, ptr addrspace(1) %pq_u, align 4
  %nlo_u0 = and i32 %qw_u, 15
  %shi_u0 = lshr i32 %qw_u, 4
  %nhi_u0 = and i32 %shi_u0, 15
  %flo_u0 = uitofp i32 %nlo_u0 to float
  %fhi_u0 = uitofp i32 %nhi_u0 to float
  %wlo_u0 = call float @llvm.fma.f32(float %flo_u0, float %df_u, float %mf_u)
  %whi_u0 = call float @llvm.fma.f32(float %fhi_u0, float %df_u, float %mf_u)
  %slo_u1 = lshr i32 %qw_u, 8
  %nlo_u1 = and i32 %slo_u1, 15
  %shi_u1 = lshr i32 %qw_u, 12
  %nhi_u1 = and i32 %shi_u1, 15
  %flo_u1 = uitofp i32 %nlo_u1 to float
  %fhi_u1 = uitofp i32 %nhi_u1 to float
  %wlo_u1 = call float @llvm.fma.f32(float %flo_u1, float %df_u, float %mf_u)
  %whi_u1 = call float @llvm.fma.f32(float %fhi_u1, float %df_u, float %mf_u)
  %slo_u2 = lshr i32 %qw_u, 16
  %nlo_u2 = and i32 %slo_u2, 15
  %shi_u2 = lshr i32 %qw_u, 20
  %nhi_u2 = and i32 %shi_u2, 15
  %flo_u2 = uitofp i32 %nlo_u2 to float
  %fhi_u2 = uitofp i32 %nhi_u2 to float
  %wlo_u2 = call float @llvm.fma.f32(float %flo_u2, float %df_u, float %mf_u)
  %whi_u2 = call float @llvm.fma.f32(float %fhi_u2, float %df_u, float %mf_u)
  %slo_u3 = lshr i32 %qw_u, 24
  %nlo_u3 = and i32 %slo_u3, 15
  %shi_u3 = lshr i32 %qw_u, 28
  %nhi_u3 = and i32 %shi_u3, 15
  %flo_u3 = uitofp i32 %nlo_u3 to float
  %fhi_u3 = uitofp i32 %nhi_u3 to float
  %wlo_u3 = call float @llvm.fma.f32(float %flo_u3, float %df_u, float %mf_u)
  %whi_u3 = call float @llvm.fma.f32(float %fhi_u3, float %df_u, float %mf_u)
  %xl_u0_0 = extractelement <4 x float> %vlo_0, i32 0
  %p_u0_lo0 = call float @llvm.fma.f32(float %wlo_u0, float %xl_u0_0, float %au0)
  %xh_u0_0 = extractelement <4 x float> %vhi_0, i32 0
  %p_u0_hi0 = call float @llvm.fma.f32(float %whi_u0, float %xh_u0_0, float %p_u0_lo0)
  %xl_u0_1 = extractelement <4 x float> %vlo_0, i32 1
  %p_u0_lo1 = call float @llvm.fma.f32(float %wlo_u1, float %xl_u0_1, float %p_u0_hi0)
  %xh_u0_1 = extractelement <4 x float> %vhi_0, i32 1
  %p_u0_hi1 = call float @llvm.fma.f32(float %whi_u1, float %xh_u0_1, float %p_u0_lo1)
  %xl_u0_2 = extractelement <4 x float> %vlo_0, i32 2
  %p_u0_lo2 = call float @llvm.fma.f32(float %wlo_u2, float %xl_u0_2, float %p_u0_hi1)
  %xh_u0_2 = extractelement <4 x float> %vhi_0, i32 2
  %p_u0_hi2 = call float @llvm.fma.f32(float %whi_u2, float %xh_u0_2, float %p_u0_lo2)
  %xl_u0_3 = extractelement <4 x float> %vlo_0, i32 3
  %p_u0_lo3 = call float @llvm.fma.f32(float %wlo_u3, float %xl_u0_3, float %p_u0_hi2)
  %xh_u0_3 = extractelement <4 x float> %vhi_0, i32 3
  %au0_f = call float @llvm.fma.f32(float %whi_u3, float %xh_u0_3, float %p_u0_lo3)
  %xl_u1_0 = extractelement <4 x float> %vlo_1, i32 0
  %p_u1_lo0 = call float @llvm.fma.f32(float %wlo_u0, float %xl_u1_0, float %au1)
  %xh_u1_0 = extractelement <4 x float> %vhi_1, i32 0
  %p_u1_hi0 = call float @llvm.fma.f32(float %whi_u0, float %xh_u1_0, float %p_u1_lo0)
  %xl_u1_1 = extractelement <4 x float> %vlo_1, i32 1
  %p_u1_lo1 = call float @llvm.fma.f32(float %wlo_u1, float %xl_u1_1, float %p_u1_hi0)
  %xh_u1_1 = extractelement <4 x float> %vhi_1, i32 1
  %p_u1_hi1 = call float @llvm.fma.f32(float %whi_u1, float %xh_u1_1, float %p_u1_lo1)
  %xl_u1_2 = extractelement <4 x float> %vlo_1, i32 2
  %p_u1_lo2 = call float @llvm.fma.f32(float %wlo_u2, float %xl_u1_2, float %p_u1_hi1)
  %xh_u1_2 = extractelement <4 x float> %vhi_1, i32 2
  %p_u1_hi2 = call float @llvm.fma.f32(float %whi_u2, float %xh_u1_2, float %p_u1_lo2)
  %xl_u1_3 = extractelement <4 x float> %vlo_1, i32 3
  %p_u1_lo3 = call float @llvm.fma.f32(float %wlo_u3, float %xl_u1_3, float %p_u1_hi2)
  %xh_u1_3 = extractelement <4 x float> %vhi_1, i32 3
  %au1_f = call float @llvm.fma.f32(float %whi_u3, float %xh_u1_3, float %p_u1_lo3)
  %xl_u2_0 = extractelement <4 x float> %vlo_2, i32 0
  %p_u2_lo0 = call float @llvm.fma.f32(float %wlo_u0, float %xl_u2_0, float %au2)
  %xh_u2_0 = extractelement <4 x float> %vhi_2, i32 0
  %p_u2_hi0 = call float @llvm.fma.f32(float %whi_u0, float %xh_u2_0, float %p_u2_lo0)
  %xl_u2_1 = extractelement <4 x float> %vlo_2, i32 1
  %p_u2_lo1 = call float @llvm.fma.f32(float %wlo_u1, float %xl_u2_1, float %p_u2_hi0)
  %xh_u2_1 = extractelement <4 x float> %vhi_2, i32 1
  %p_u2_hi1 = call float @llvm.fma.f32(float %whi_u1, float %xh_u2_1, float %p_u2_lo1)
  %xl_u2_2 = extractelement <4 x float> %vlo_2, i32 2
  %p_u2_lo2 = call float @llvm.fma.f32(float %wlo_u2, float %xl_u2_2, float %p_u2_hi1)
  %xh_u2_2 = extractelement <4 x float> %vhi_2, i32 2
  %p_u2_hi2 = call float @llvm.fma.f32(float %whi_u2, float %xh_u2_2, float %p_u2_lo2)
  %xl_u2_3 = extractelement <4 x float> %vlo_2, i32 3
  %p_u2_lo3 = call float @llvm.fma.f32(float %wlo_u3, float %xl_u2_3, float %p_u2_hi2)
  %xh_u2_3 = extractelement <4 x float> %vhi_2, i32 3
  %au2_f = call float @llvm.fma.f32(float %whi_u3, float %xh_u2_3, float %p_u2_lo3)
  %xl_u3_0 = extractelement <4 x float> %vlo_3, i32 0
  %p_u3_lo0 = call float @llvm.fma.f32(float %wlo_u0, float %xl_u3_0, float %au3)
  %xh_u3_0 = extractelement <4 x float> %vhi_3, i32 0
  %p_u3_hi0 = call float @llvm.fma.f32(float %whi_u0, float %xh_u3_0, float %p_u3_lo0)
  %xl_u3_1 = extractelement <4 x float> %vlo_3, i32 1
  %p_u3_lo1 = call float @llvm.fma.f32(float %wlo_u1, float %xl_u3_1, float %p_u3_hi0)
  %xh_u3_1 = extractelement <4 x float> %vhi_3, i32 1
  %p_u3_hi1 = call float @llvm.fma.f32(float %whi_u1, float %xh_u3_1, float %p_u3_lo1)
  %xl_u3_2 = extractelement <4 x float> %vlo_3, i32 2
  %p_u3_lo2 = call float @llvm.fma.f32(float %wlo_u2, float %xl_u3_2, float %p_u3_hi1)
  %xh_u3_2 = extractelement <4 x float> %vhi_3, i32 2
  %p_u3_hi2 = call float @llvm.fma.f32(float %whi_u2, float %xh_u3_2, float %p_u3_lo2)
  %xl_u3_3 = extractelement <4 x float> %vlo_3, i32 3
  %p_u3_lo3 = call float @llvm.fma.f32(float %wlo_u3, float %xl_u3_3, float %p_u3_hi2)
  %xh_u3_3 = extractelement <4 x float> %vhi_3, i32 3
  %au3_f = call float @llvm.fma.f32(float %whi_u3, float %xh_u3_3, float %p_u3_lo3)
  %xl_u4_0 = extractelement <4 x float> %vlo_4, i32 0
  %p_u4_lo0 = call float @llvm.fma.f32(float %wlo_u0, float %xl_u4_0, float %au4)
  %xh_u4_0 = extractelement <4 x float> %vhi_4, i32 0
  %p_u4_hi0 = call float @llvm.fma.f32(float %whi_u0, float %xh_u4_0, float %p_u4_lo0)
  %xl_u4_1 = extractelement <4 x float> %vlo_4, i32 1
  %p_u4_lo1 = call float @llvm.fma.f32(float %wlo_u1, float %xl_u4_1, float %p_u4_hi0)
  %xh_u4_1 = extractelement <4 x float> %vhi_4, i32 1
  %p_u4_hi1 = call float @llvm.fma.f32(float %whi_u1, float %xh_u4_1, float %p_u4_lo1)
  %xl_u4_2 = extractelement <4 x float> %vlo_4, i32 2
  %p_u4_lo2 = call float @llvm.fma.f32(float %wlo_u2, float %xl_u4_2, float %p_u4_hi1)
  %xh_u4_2 = extractelement <4 x float> %vhi_4, i32 2
  %p_u4_hi2 = call float @llvm.fma.f32(float %whi_u2, float %xh_u4_2, float %p_u4_lo2)
  %xl_u4_3 = extractelement <4 x float> %vlo_4, i32 3
  %p_u4_lo3 = call float @llvm.fma.f32(float %wlo_u3, float %xl_u4_3, float %p_u4_hi2)
  %xh_u4_3 = extractelement <4 x float> %vhi_4, i32 3
  %au4_f = call float @llvm.fma.f32(float %whi_u3, float %xh_u4_3, float %p_u4_lo3)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %reduce

reduce:
  %sg0 = call float @w10_wave_sum(float %ag0_f)
  %su0 = call float @w10_wave_sum(float %au0_f)
  %sg1 = call float @w10_wave_sum(float %ag1_f)
  %su1 = call float @w10_wave_sum(float %au1_f)
  %sg2 = call float @w10_wave_sum(float %ag2_f)
  %su2 = call float @w10_wave_sum(float %au2_f)
  %sg3 = call float @w10_wave_sum(float %ag3_f)
  %su3 = call float @w10_wave_sum(float %au3_f)
  %sg4 = call float @w10_wave_sum(float %ag4_f)
  %su4 = call float @w10_wave_sum(float %au4_f)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit
store:
  %nlim = fneg float %limit
  br i1 %b0_ok, label %st_0, label %sn_0
st_0:
  %gc_0  = call float @llvm.minnum.f32(float %sg0, float %limit)
  %u1_0  = call float @llvm.maxnum.f32(float %su0, float %nlim)
  %uc_0  = call float @llvm.minnum.f32(float %u1_0, float %limit)
  %ng_0  = fneg float %gc_0
  %ngl_0 = fmul float %ng_0, 0x3FF7154760000000
  %ex_0  = call float @llvm.exp2.f32(float %ngl_0)
  %den_0 = fadd float %ex_0, 1.000000e+00
  %sig_0 = fdiv float 1.000000e+00, %den_0
  %sil_0 = fmul float %gc_0, %sig_0
  %out_0 = fmul float %sil_0, %uc_0
  %mo_0  = mul i64 0, %M64
  %mi_0  = add i64 %mo_0, %row64
  %pm_0  = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %mi_0
  store float %out_0, ptr addrspace(1) %pm_0, align 4
  br label %sn_0
sn_0:
  br i1 %b1_ok, label %st_1, label %sn_1
st_1:
  %gc_1  = call float @llvm.minnum.f32(float %sg1, float %limit)
  %u1_1  = call float @llvm.maxnum.f32(float %su1, float %nlim)
  %uc_1  = call float @llvm.minnum.f32(float %u1_1, float %limit)
  %ng_1  = fneg float %gc_1
  %ngl_1 = fmul float %ng_1, 0x3FF7154760000000
  %ex_1  = call float @llvm.exp2.f32(float %ngl_1)
  %den_1 = fadd float %ex_1, 1.000000e+00
  %sig_1 = fdiv float 1.000000e+00, %den_1
  %sil_1 = fmul float %gc_1, %sig_1
  %out_1 = fmul float %sil_1, %uc_1
  %mo_1  = mul i64 1, %M64
  %mi_1  = add i64 %mo_1, %row64
  %pm_1  = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %mi_1
  store float %out_1, ptr addrspace(1) %pm_1, align 4
  br label %sn_1
sn_1:
  br i1 %b2_ok, label %st_2, label %sn_2
st_2:
  %gc_2  = call float @llvm.minnum.f32(float %sg2, float %limit)
  %u1_2  = call float @llvm.maxnum.f32(float %su2, float %nlim)
  %uc_2  = call float @llvm.minnum.f32(float %u1_2, float %limit)
  %ng_2  = fneg float %gc_2
  %ngl_2 = fmul float %ng_2, 0x3FF7154760000000
  %ex_2  = call float @llvm.exp2.f32(float %ngl_2)
  %den_2 = fadd float %ex_2, 1.000000e+00
  %sig_2 = fdiv float 1.000000e+00, %den_2
  %sil_2 = fmul float %gc_2, %sig_2
  %out_2 = fmul float %sil_2, %uc_2
  %mo_2  = mul i64 2, %M64
  %mi_2  = add i64 %mo_2, %row64
  %pm_2  = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %mi_2
  store float %out_2, ptr addrspace(1) %pm_2, align 4
  br label %sn_2
sn_2:
  br i1 %b3_ok, label %st_3, label %sn_3
st_3:
  %gc_3  = call float @llvm.minnum.f32(float %sg3, float %limit)
  %u1_3  = call float @llvm.maxnum.f32(float %su3, float %nlim)
  %uc_3  = call float @llvm.minnum.f32(float %u1_3, float %limit)
  %ng_3  = fneg float %gc_3
  %ngl_3 = fmul float %ng_3, 0x3FF7154760000000
  %ex_3  = call float @llvm.exp2.f32(float %ngl_3)
  %den_3 = fadd float %ex_3, 1.000000e+00
  %sig_3 = fdiv float 1.000000e+00, %den_3
  %sil_3 = fmul float %gc_3, %sig_3
  %out_3 = fmul float %sil_3, %uc_3
  %mo_3  = mul i64 3, %M64
  %mi_3  = add i64 %mo_3, %row64
  %pm_3  = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %mi_3
  store float %out_3, ptr addrspace(1) %pm_3, align 4
  br label %sn_3
sn_3:
  br i1 %b4_ok, label %st_4, label %sn_4
st_4:
  %gc_4  = call float @llvm.minnum.f32(float %sg4, float %limit)
  %u1_4  = call float @llvm.maxnum.f32(float %su4, float %nlim)
  %uc_4  = call float @llvm.minnum.f32(float %u1_4, float %limit)
  %ng_4  = fneg float %gc_4
  %ngl_4 = fmul float %ng_4, 0x3FF7154760000000
  %ex_4  = call float @llvm.exp2.f32(float %ngl_4)
  %den_4 = fadd float %ex_4, 1.000000e+00
  %sig_4 = fdiv float 1.000000e+00, %den_4
  %sil_4 = fmul float %gc_4, %sig_4
  %out_4 = fmul float %sil_4, %uc_4
  %mo_4  = mul i64 4, %M64
  %mi_4  = add i64 %mo_4, %row64
  %pm_4  = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %mi_4
  store float %out_4, ptr addrspace(1) %pm_4, align 4
  br label %sn_4
sn_4:
  br label %exit
exit:
  ret void
}

; ----------------------------------------------------------------------------
; ds41_gemm_d4_gu_swiglu_b7_w32 — Fused JKO_D4 Shared-Expert Gate+Up+SwiGLU (B<=7)
; ----------------------------------------------------------------------------
define amdgpu_kernel void @ds41_gemm_d4_gu_swiglu_b7_w32(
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
  %wg_base = getelementptr inbounds i8, ptr addrspace(1) %Wg, i64 %w_off
  %wu_base = getelementptr inbounds i8, ptr addrspace(1) %Wu, i64 %w_off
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
  %ag0 = phi float [ 0.0, %prep ], [ %ag0_f, %bloop ]
  %au0 = phi float [ 0.0, %prep ], [ %au0_f, %bloop ]
  %ag1 = phi float [ 0.0, %prep ], [ %ag1_f, %bloop ]
  %au1 = phi float [ 0.0, %prep ], [ %au1_f, %bloop ]
  %ag2 = phi float [ 0.0, %prep ], [ %ag2_f, %bloop ]
  %au2 = phi float [ 0.0, %prep ], [ %au2_f, %bloop ]
  %ag3 = phi float [ 0.0, %prep ], [ %ag3_f, %bloop ]
  %au3 = phi float [ 0.0, %prep ], [ %au3_f, %bloop ]
  %ag4 = phi float [ 0.0, %prep ], [ %ag4_f, %bloop ]
  %au4 = phi float [ 0.0, %prep ], [ %au4_f, %bloop ]
  %ag5 = phi float [ 0.0, %prep ], [ %ag5_f, %bloop ]
  %au5 = phi float [ 0.0, %prep ], [ %au5_f, %bloop ]
  %ag6 = phi float [ 0.0, %prep ], [ %ag6_f, %bloop ]
  %au6 = phi float [ 0.0, %prep ], [ %au6_f, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 144
  %blkg = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff
  %blku = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %idx_lo = add i64 %kb64, %x_l_lo64
  %idx_hi = add i64 %idx_lo, 32
  %pxlo_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_lo
  %pxhi_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_hi
  %vlo_0  = load <4 x float>, ptr addrspace(1) %pxlo_0, align 16
  %vhi_0  = load <4 x float>, ptr addrspace(1) %pxhi_0, align 16
  %pxlo_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %idx_lo
  %pxhi_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %idx_hi
  %vlo_1  = load <4 x float>, ptr addrspace(1) %pxlo_1, align 16
  %vhi_1  = load <4 x float>, ptr addrspace(1) %pxhi_1, align 16
  %pxlo_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %idx_lo
  %pxhi_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %idx_hi
  %vlo_2  = load <4 x float>, ptr addrspace(1) %pxlo_2, align 16
  %vhi_2  = load <4 x float>, ptr addrspace(1) %pxhi_2, align 16
  %pxlo_3 = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %idx_lo
  %pxhi_3 = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %idx_hi
  %vlo_3  = load <4 x float>, ptr addrspace(1) %pxlo_3, align 16
  %vhi_3  = load <4 x float>, ptr addrspace(1) %pxhi_3, align 16
  %pxlo_4 = getelementptr inbounds float, ptr addrspace(1) %x4_base, i64 %idx_lo
  %pxhi_4 = getelementptr inbounds float, ptr addrspace(1) %x4_base, i64 %idx_hi
  %vlo_4  = load <4 x float>, ptr addrspace(1) %pxlo_4, align 16
  %vhi_4  = load <4 x float>, ptr addrspace(1) %pxhi_4, align 16
  %pxlo_5 = getelementptr inbounds float, ptr addrspace(1) %x5_base, i64 %idx_lo
  %pxhi_5 = getelementptr inbounds float, ptr addrspace(1) %x5_base, i64 %idx_hi
  %vlo_5  = load <4 x float>, ptr addrspace(1) %pxlo_5, align 16
  %vhi_5  = load <4 x float>, ptr addrspace(1) %pxhi_5, align 16
  %pxlo_6 = getelementptr inbounds float, ptr addrspace(1) %x6_base, i64 %idx_lo
  %pxhi_6 = getelementptr inbounds float, ptr addrspace(1) %x6_base, i64 %idx_hi
  %vlo_6  = load <4 x float>, ptr addrspace(1) %pxlo_6, align 16
  %vhi_6  = load <4 x float>, ptr addrspace(1) %pxhi_6, align 16
  %pdm_g = getelementptr inbounds i8, ptr addrspace(1) %blkg, i64 %dm_off64
  %dm2_g = load <2 x half>, ptr addrspace(1) %pdm_g, align 4
  %dh_g  = extractelement <2 x half> %dm2_g, i32 0
  %mh_g  = extractelement <2 x half> %dm2_g, i32 1
  %df_g  = fpext half %dh_g to float
  %mf_g  = fpext half %mh_g to float
  %pq_g  = getelementptr inbounds i8, ptr addrspace(1) %blkg, i64 %q_off64
  %qw_g  = load i32, ptr addrspace(1) %pq_g, align 4
  %nlo_g0 = and i32 %qw_g, 15
  %shi_g0 = lshr i32 %qw_g, 4
  %nhi_g0 = and i32 %shi_g0, 15
  %flo_g0 = uitofp i32 %nlo_g0 to float
  %fhi_g0 = uitofp i32 %nhi_g0 to float
  %wlo_g0 = call float @llvm.fma.f32(float %flo_g0, float %df_g, float %mf_g)
  %whi_g0 = call float @llvm.fma.f32(float %fhi_g0, float %df_g, float %mf_g)
  %slo_g1 = lshr i32 %qw_g, 8
  %nlo_g1 = and i32 %slo_g1, 15
  %shi_g1 = lshr i32 %qw_g, 12
  %nhi_g1 = and i32 %shi_g1, 15
  %flo_g1 = uitofp i32 %nlo_g1 to float
  %fhi_g1 = uitofp i32 %nhi_g1 to float
  %wlo_g1 = call float @llvm.fma.f32(float %flo_g1, float %df_g, float %mf_g)
  %whi_g1 = call float @llvm.fma.f32(float %fhi_g1, float %df_g, float %mf_g)
  %slo_g2 = lshr i32 %qw_g, 16
  %nlo_g2 = and i32 %slo_g2, 15
  %shi_g2 = lshr i32 %qw_g, 20
  %nhi_g2 = and i32 %shi_g2, 15
  %flo_g2 = uitofp i32 %nlo_g2 to float
  %fhi_g2 = uitofp i32 %nhi_g2 to float
  %wlo_g2 = call float @llvm.fma.f32(float %flo_g2, float %df_g, float %mf_g)
  %whi_g2 = call float @llvm.fma.f32(float %fhi_g2, float %df_g, float %mf_g)
  %slo_g3 = lshr i32 %qw_g, 24
  %nlo_g3 = and i32 %slo_g3, 15
  %shi_g3 = lshr i32 %qw_g, 28
  %nhi_g3 = and i32 %shi_g3, 15
  %flo_g3 = uitofp i32 %nlo_g3 to float
  %fhi_g3 = uitofp i32 %nhi_g3 to float
  %wlo_g3 = call float @llvm.fma.f32(float %flo_g3, float %df_g, float %mf_g)
  %whi_g3 = call float @llvm.fma.f32(float %fhi_g3, float %df_g, float %mf_g)
  %xl_g0_0 = extractelement <4 x float> %vlo_0, i32 0
  %p_g0_lo0 = call float @llvm.fma.f32(float %wlo_g0, float %xl_g0_0, float %ag0)
  %xh_g0_0 = extractelement <4 x float> %vhi_0, i32 0
  %p_g0_hi0 = call float @llvm.fma.f32(float %whi_g0, float %xh_g0_0, float %p_g0_lo0)
  %xl_g0_1 = extractelement <4 x float> %vlo_0, i32 1
  %p_g0_lo1 = call float @llvm.fma.f32(float %wlo_g1, float %xl_g0_1, float %p_g0_hi0)
  %xh_g0_1 = extractelement <4 x float> %vhi_0, i32 1
  %p_g0_hi1 = call float @llvm.fma.f32(float %whi_g1, float %xh_g0_1, float %p_g0_lo1)
  %xl_g0_2 = extractelement <4 x float> %vlo_0, i32 2
  %p_g0_lo2 = call float @llvm.fma.f32(float %wlo_g2, float %xl_g0_2, float %p_g0_hi1)
  %xh_g0_2 = extractelement <4 x float> %vhi_0, i32 2
  %p_g0_hi2 = call float @llvm.fma.f32(float %whi_g2, float %xh_g0_2, float %p_g0_lo2)
  %xl_g0_3 = extractelement <4 x float> %vlo_0, i32 3
  %p_g0_lo3 = call float @llvm.fma.f32(float %wlo_g3, float %xl_g0_3, float %p_g0_hi2)
  %xh_g0_3 = extractelement <4 x float> %vhi_0, i32 3
  %ag0_f = call float @llvm.fma.f32(float %whi_g3, float %xh_g0_3, float %p_g0_lo3)
  %xl_g1_0 = extractelement <4 x float> %vlo_1, i32 0
  %p_g1_lo0 = call float @llvm.fma.f32(float %wlo_g0, float %xl_g1_0, float %ag1)
  %xh_g1_0 = extractelement <4 x float> %vhi_1, i32 0
  %p_g1_hi0 = call float @llvm.fma.f32(float %whi_g0, float %xh_g1_0, float %p_g1_lo0)
  %xl_g1_1 = extractelement <4 x float> %vlo_1, i32 1
  %p_g1_lo1 = call float @llvm.fma.f32(float %wlo_g1, float %xl_g1_1, float %p_g1_hi0)
  %xh_g1_1 = extractelement <4 x float> %vhi_1, i32 1
  %p_g1_hi1 = call float @llvm.fma.f32(float %whi_g1, float %xh_g1_1, float %p_g1_lo1)
  %xl_g1_2 = extractelement <4 x float> %vlo_1, i32 2
  %p_g1_lo2 = call float @llvm.fma.f32(float %wlo_g2, float %xl_g1_2, float %p_g1_hi1)
  %xh_g1_2 = extractelement <4 x float> %vhi_1, i32 2
  %p_g1_hi2 = call float @llvm.fma.f32(float %whi_g2, float %xh_g1_2, float %p_g1_lo2)
  %xl_g1_3 = extractelement <4 x float> %vlo_1, i32 3
  %p_g1_lo3 = call float @llvm.fma.f32(float %wlo_g3, float %xl_g1_3, float %p_g1_hi2)
  %xh_g1_3 = extractelement <4 x float> %vhi_1, i32 3
  %ag1_f = call float @llvm.fma.f32(float %whi_g3, float %xh_g1_3, float %p_g1_lo3)
  %xl_g2_0 = extractelement <4 x float> %vlo_2, i32 0
  %p_g2_lo0 = call float @llvm.fma.f32(float %wlo_g0, float %xl_g2_0, float %ag2)
  %xh_g2_0 = extractelement <4 x float> %vhi_2, i32 0
  %p_g2_hi0 = call float @llvm.fma.f32(float %whi_g0, float %xh_g2_0, float %p_g2_lo0)
  %xl_g2_1 = extractelement <4 x float> %vlo_2, i32 1
  %p_g2_lo1 = call float @llvm.fma.f32(float %wlo_g1, float %xl_g2_1, float %p_g2_hi0)
  %xh_g2_1 = extractelement <4 x float> %vhi_2, i32 1
  %p_g2_hi1 = call float @llvm.fma.f32(float %whi_g1, float %xh_g2_1, float %p_g2_lo1)
  %xl_g2_2 = extractelement <4 x float> %vlo_2, i32 2
  %p_g2_lo2 = call float @llvm.fma.f32(float %wlo_g2, float %xl_g2_2, float %p_g2_hi1)
  %xh_g2_2 = extractelement <4 x float> %vhi_2, i32 2
  %p_g2_hi2 = call float @llvm.fma.f32(float %whi_g2, float %xh_g2_2, float %p_g2_lo2)
  %xl_g2_3 = extractelement <4 x float> %vlo_2, i32 3
  %p_g2_lo3 = call float @llvm.fma.f32(float %wlo_g3, float %xl_g2_3, float %p_g2_hi2)
  %xh_g2_3 = extractelement <4 x float> %vhi_2, i32 3
  %ag2_f = call float @llvm.fma.f32(float %whi_g3, float %xh_g2_3, float %p_g2_lo3)
  %xl_g3_0 = extractelement <4 x float> %vlo_3, i32 0
  %p_g3_lo0 = call float @llvm.fma.f32(float %wlo_g0, float %xl_g3_0, float %ag3)
  %xh_g3_0 = extractelement <4 x float> %vhi_3, i32 0
  %p_g3_hi0 = call float @llvm.fma.f32(float %whi_g0, float %xh_g3_0, float %p_g3_lo0)
  %xl_g3_1 = extractelement <4 x float> %vlo_3, i32 1
  %p_g3_lo1 = call float @llvm.fma.f32(float %wlo_g1, float %xl_g3_1, float %p_g3_hi0)
  %xh_g3_1 = extractelement <4 x float> %vhi_3, i32 1
  %p_g3_hi1 = call float @llvm.fma.f32(float %whi_g1, float %xh_g3_1, float %p_g3_lo1)
  %xl_g3_2 = extractelement <4 x float> %vlo_3, i32 2
  %p_g3_lo2 = call float @llvm.fma.f32(float %wlo_g2, float %xl_g3_2, float %p_g3_hi1)
  %xh_g3_2 = extractelement <4 x float> %vhi_3, i32 2
  %p_g3_hi2 = call float @llvm.fma.f32(float %whi_g2, float %xh_g3_2, float %p_g3_lo2)
  %xl_g3_3 = extractelement <4 x float> %vlo_3, i32 3
  %p_g3_lo3 = call float @llvm.fma.f32(float %wlo_g3, float %xl_g3_3, float %p_g3_hi2)
  %xh_g3_3 = extractelement <4 x float> %vhi_3, i32 3
  %ag3_f = call float @llvm.fma.f32(float %whi_g3, float %xh_g3_3, float %p_g3_lo3)
  %xl_g4_0 = extractelement <4 x float> %vlo_4, i32 0
  %p_g4_lo0 = call float @llvm.fma.f32(float %wlo_g0, float %xl_g4_0, float %ag4)
  %xh_g4_0 = extractelement <4 x float> %vhi_4, i32 0
  %p_g4_hi0 = call float @llvm.fma.f32(float %whi_g0, float %xh_g4_0, float %p_g4_lo0)
  %xl_g4_1 = extractelement <4 x float> %vlo_4, i32 1
  %p_g4_lo1 = call float @llvm.fma.f32(float %wlo_g1, float %xl_g4_1, float %p_g4_hi0)
  %xh_g4_1 = extractelement <4 x float> %vhi_4, i32 1
  %p_g4_hi1 = call float @llvm.fma.f32(float %whi_g1, float %xh_g4_1, float %p_g4_lo1)
  %xl_g4_2 = extractelement <4 x float> %vlo_4, i32 2
  %p_g4_lo2 = call float @llvm.fma.f32(float %wlo_g2, float %xl_g4_2, float %p_g4_hi1)
  %xh_g4_2 = extractelement <4 x float> %vhi_4, i32 2
  %p_g4_hi2 = call float @llvm.fma.f32(float %whi_g2, float %xh_g4_2, float %p_g4_lo2)
  %xl_g4_3 = extractelement <4 x float> %vlo_4, i32 3
  %p_g4_lo3 = call float @llvm.fma.f32(float %wlo_g3, float %xl_g4_3, float %p_g4_hi2)
  %xh_g4_3 = extractelement <4 x float> %vhi_4, i32 3
  %ag4_f = call float @llvm.fma.f32(float %whi_g3, float %xh_g4_3, float %p_g4_lo3)
  %xl_g5_0 = extractelement <4 x float> %vlo_5, i32 0
  %p_g5_lo0 = call float @llvm.fma.f32(float %wlo_g0, float %xl_g5_0, float %ag5)
  %xh_g5_0 = extractelement <4 x float> %vhi_5, i32 0
  %p_g5_hi0 = call float @llvm.fma.f32(float %whi_g0, float %xh_g5_0, float %p_g5_lo0)
  %xl_g5_1 = extractelement <4 x float> %vlo_5, i32 1
  %p_g5_lo1 = call float @llvm.fma.f32(float %wlo_g1, float %xl_g5_1, float %p_g5_hi0)
  %xh_g5_1 = extractelement <4 x float> %vhi_5, i32 1
  %p_g5_hi1 = call float @llvm.fma.f32(float %whi_g1, float %xh_g5_1, float %p_g5_lo1)
  %xl_g5_2 = extractelement <4 x float> %vlo_5, i32 2
  %p_g5_lo2 = call float @llvm.fma.f32(float %wlo_g2, float %xl_g5_2, float %p_g5_hi1)
  %xh_g5_2 = extractelement <4 x float> %vhi_5, i32 2
  %p_g5_hi2 = call float @llvm.fma.f32(float %whi_g2, float %xh_g5_2, float %p_g5_lo2)
  %xl_g5_3 = extractelement <4 x float> %vlo_5, i32 3
  %p_g5_lo3 = call float @llvm.fma.f32(float %wlo_g3, float %xl_g5_3, float %p_g5_hi2)
  %xh_g5_3 = extractelement <4 x float> %vhi_5, i32 3
  %ag5_f = call float @llvm.fma.f32(float %whi_g3, float %xh_g5_3, float %p_g5_lo3)
  %xl_g6_0 = extractelement <4 x float> %vlo_6, i32 0
  %p_g6_lo0 = call float @llvm.fma.f32(float %wlo_g0, float %xl_g6_0, float %ag6)
  %xh_g6_0 = extractelement <4 x float> %vhi_6, i32 0
  %p_g6_hi0 = call float @llvm.fma.f32(float %whi_g0, float %xh_g6_0, float %p_g6_lo0)
  %xl_g6_1 = extractelement <4 x float> %vlo_6, i32 1
  %p_g6_lo1 = call float @llvm.fma.f32(float %wlo_g1, float %xl_g6_1, float %p_g6_hi0)
  %xh_g6_1 = extractelement <4 x float> %vhi_6, i32 1
  %p_g6_hi1 = call float @llvm.fma.f32(float %whi_g1, float %xh_g6_1, float %p_g6_lo1)
  %xl_g6_2 = extractelement <4 x float> %vlo_6, i32 2
  %p_g6_lo2 = call float @llvm.fma.f32(float %wlo_g2, float %xl_g6_2, float %p_g6_hi1)
  %xh_g6_2 = extractelement <4 x float> %vhi_6, i32 2
  %p_g6_hi2 = call float @llvm.fma.f32(float %whi_g2, float %xh_g6_2, float %p_g6_lo2)
  %xl_g6_3 = extractelement <4 x float> %vlo_6, i32 3
  %p_g6_lo3 = call float @llvm.fma.f32(float %wlo_g3, float %xl_g6_3, float %p_g6_hi2)
  %xh_g6_3 = extractelement <4 x float> %vhi_6, i32 3
  %ag6_f = call float @llvm.fma.f32(float %whi_g3, float %xh_g6_3, float %p_g6_lo3)
  %pdm_u = getelementptr inbounds i8, ptr addrspace(1) %blku, i64 %dm_off64
  %dm2_u = load <2 x half>, ptr addrspace(1) %pdm_u, align 4
  %dh_u  = extractelement <2 x half> %dm2_u, i32 0
  %mh_u  = extractelement <2 x half> %dm2_u, i32 1
  %df_u  = fpext half %dh_u to float
  %mf_u  = fpext half %mh_u to float
  %pq_u  = getelementptr inbounds i8, ptr addrspace(1) %blku, i64 %q_off64
  %qw_u  = load i32, ptr addrspace(1) %pq_u, align 4
  %nlo_u0 = and i32 %qw_u, 15
  %shi_u0 = lshr i32 %qw_u, 4
  %nhi_u0 = and i32 %shi_u0, 15
  %flo_u0 = uitofp i32 %nlo_u0 to float
  %fhi_u0 = uitofp i32 %nhi_u0 to float
  %wlo_u0 = call float @llvm.fma.f32(float %flo_u0, float %df_u, float %mf_u)
  %whi_u0 = call float @llvm.fma.f32(float %fhi_u0, float %df_u, float %mf_u)
  %slo_u1 = lshr i32 %qw_u, 8
  %nlo_u1 = and i32 %slo_u1, 15
  %shi_u1 = lshr i32 %qw_u, 12
  %nhi_u1 = and i32 %shi_u1, 15
  %flo_u1 = uitofp i32 %nlo_u1 to float
  %fhi_u1 = uitofp i32 %nhi_u1 to float
  %wlo_u1 = call float @llvm.fma.f32(float %flo_u1, float %df_u, float %mf_u)
  %whi_u1 = call float @llvm.fma.f32(float %fhi_u1, float %df_u, float %mf_u)
  %slo_u2 = lshr i32 %qw_u, 16
  %nlo_u2 = and i32 %slo_u2, 15
  %shi_u2 = lshr i32 %qw_u, 20
  %nhi_u2 = and i32 %shi_u2, 15
  %flo_u2 = uitofp i32 %nlo_u2 to float
  %fhi_u2 = uitofp i32 %nhi_u2 to float
  %wlo_u2 = call float @llvm.fma.f32(float %flo_u2, float %df_u, float %mf_u)
  %whi_u2 = call float @llvm.fma.f32(float %fhi_u2, float %df_u, float %mf_u)
  %slo_u3 = lshr i32 %qw_u, 24
  %nlo_u3 = and i32 %slo_u3, 15
  %shi_u3 = lshr i32 %qw_u, 28
  %nhi_u3 = and i32 %shi_u3, 15
  %flo_u3 = uitofp i32 %nlo_u3 to float
  %fhi_u3 = uitofp i32 %nhi_u3 to float
  %wlo_u3 = call float @llvm.fma.f32(float %flo_u3, float %df_u, float %mf_u)
  %whi_u3 = call float @llvm.fma.f32(float %fhi_u3, float %df_u, float %mf_u)
  %xl_u0_0 = extractelement <4 x float> %vlo_0, i32 0
  %p_u0_lo0 = call float @llvm.fma.f32(float %wlo_u0, float %xl_u0_0, float %au0)
  %xh_u0_0 = extractelement <4 x float> %vhi_0, i32 0
  %p_u0_hi0 = call float @llvm.fma.f32(float %whi_u0, float %xh_u0_0, float %p_u0_lo0)
  %xl_u0_1 = extractelement <4 x float> %vlo_0, i32 1
  %p_u0_lo1 = call float @llvm.fma.f32(float %wlo_u1, float %xl_u0_1, float %p_u0_hi0)
  %xh_u0_1 = extractelement <4 x float> %vhi_0, i32 1
  %p_u0_hi1 = call float @llvm.fma.f32(float %whi_u1, float %xh_u0_1, float %p_u0_lo1)
  %xl_u0_2 = extractelement <4 x float> %vlo_0, i32 2
  %p_u0_lo2 = call float @llvm.fma.f32(float %wlo_u2, float %xl_u0_2, float %p_u0_hi1)
  %xh_u0_2 = extractelement <4 x float> %vhi_0, i32 2
  %p_u0_hi2 = call float @llvm.fma.f32(float %whi_u2, float %xh_u0_2, float %p_u0_lo2)
  %xl_u0_3 = extractelement <4 x float> %vlo_0, i32 3
  %p_u0_lo3 = call float @llvm.fma.f32(float %wlo_u3, float %xl_u0_3, float %p_u0_hi2)
  %xh_u0_3 = extractelement <4 x float> %vhi_0, i32 3
  %au0_f = call float @llvm.fma.f32(float %whi_u3, float %xh_u0_3, float %p_u0_lo3)
  %xl_u1_0 = extractelement <4 x float> %vlo_1, i32 0
  %p_u1_lo0 = call float @llvm.fma.f32(float %wlo_u0, float %xl_u1_0, float %au1)
  %xh_u1_0 = extractelement <4 x float> %vhi_1, i32 0
  %p_u1_hi0 = call float @llvm.fma.f32(float %whi_u0, float %xh_u1_0, float %p_u1_lo0)
  %xl_u1_1 = extractelement <4 x float> %vlo_1, i32 1
  %p_u1_lo1 = call float @llvm.fma.f32(float %wlo_u1, float %xl_u1_1, float %p_u1_hi0)
  %xh_u1_1 = extractelement <4 x float> %vhi_1, i32 1
  %p_u1_hi1 = call float @llvm.fma.f32(float %whi_u1, float %xh_u1_1, float %p_u1_lo1)
  %xl_u1_2 = extractelement <4 x float> %vlo_1, i32 2
  %p_u1_lo2 = call float @llvm.fma.f32(float %wlo_u2, float %xl_u1_2, float %p_u1_hi1)
  %xh_u1_2 = extractelement <4 x float> %vhi_1, i32 2
  %p_u1_hi2 = call float @llvm.fma.f32(float %whi_u2, float %xh_u1_2, float %p_u1_lo2)
  %xl_u1_3 = extractelement <4 x float> %vlo_1, i32 3
  %p_u1_lo3 = call float @llvm.fma.f32(float %wlo_u3, float %xl_u1_3, float %p_u1_hi2)
  %xh_u1_3 = extractelement <4 x float> %vhi_1, i32 3
  %au1_f = call float @llvm.fma.f32(float %whi_u3, float %xh_u1_3, float %p_u1_lo3)
  %xl_u2_0 = extractelement <4 x float> %vlo_2, i32 0
  %p_u2_lo0 = call float @llvm.fma.f32(float %wlo_u0, float %xl_u2_0, float %au2)
  %xh_u2_0 = extractelement <4 x float> %vhi_2, i32 0
  %p_u2_hi0 = call float @llvm.fma.f32(float %whi_u0, float %xh_u2_0, float %p_u2_lo0)
  %xl_u2_1 = extractelement <4 x float> %vlo_2, i32 1
  %p_u2_lo1 = call float @llvm.fma.f32(float %wlo_u1, float %xl_u2_1, float %p_u2_hi0)
  %xh_u2_1 = extractelement <4 x float> %vhi_2, i32 1
  %p_u2_hi1 = call float @llvm.fma.f32(float %whi_u1, float %xh_u2_1, float %p_u2_lo1)
  %xl_u2_2 = extractelement <4 x float> %vlo_2, i32 2
  %p_u2_lo2 = call float @llvm.fma.f32(float %wlo_u2, float %xl_u2_2, float %p_u2_hi1)
  %xh_u2_2 = extractelement <4 x float> %vhi_2, i32 2
  %p_u2_hi2 = call float @llvm.fma.f32(float %whi_u2, float %xh_u2_2, float %p_u2_lo2)
  %xl_u2_3 = extractelement <4 x float> %vlo_2, i32 3
  %p_u2_lo3 = call float @llvm.fma.f32(float %wlo_u3, float %xl_u2_3, float %p_u2_hi2)
  %xh_u2_3 = extractelement <4 x float> %vhi_2, i32 3
  %au2_f = call float @llvm.fma.f32(float %whi_u3, float %xh_u2_3, float %p_u2_lo3)
  %xl_u3_0 = extractelement <4 x float> %vlo_3, i32 0
  %p_u3_lo0 = call float @llvm.fma.f32(float %wlo_u0, float %xl_u3_0, float %au3)
  %xh_u3_0 = extractelement <4 x float> %vhi_3, i32 0
  %p_u3_hi0 = call float @llvm.fma.f32(float %whi_u0, float %xh_u3_0, float %p_u3_lo0)
  %xl_u3_1 = extractelement <4 x float> %vlo_3, i32 1
  %p_u3_lo1 = call float @llvm.fma.f32(float %wlo_u1, float %xl_u3_1, float %p_u3_hi0)
  %xh_u3_1 = extractelement <4 x float> %vhi_3, i32 1
  %p_u3_hi1 = call float @llvm.fma.f32(float %whi_u1, float %xh_u3_1, float %p_u3_lo1)
  %xl_u3_2 = extractelement <4 x float> %vlo_3, i32 2
  %p_u3_lo2 = call float @llvm.fma.f32(float %wlo_u2, float %xl_u3_2, float %p_u3_hi1)
  %xh_u3_2 = extractelement <4 x float> %vhi_3, i32 2
  %p_u3_hi2 = call float @llvm.fma.f32(float %whi_u2, float %xh_u3_2, float %p_u3_lo2)
  %xl_u3_3 = extractelement <4 x float> %vlo_3, i32 3
  %p_u3_lo3 = call float @llvm.fma.f32(float %wlo_u3, float %xl_u3_3, float %p_u3_hi2)
  %xh_u3_3 = extractelement <4 x float> %vhi_3, i32 3
  %au3_f = call float @llvm.fma.f32(float %whi_u3, float %xh_u3_3, float %p_u3_lo3)
  %xl_u4_0 = extractelement <4 x float> %vlo_4, i32 0
  %p_u4_lo0 = call float @llvm.fma.f32(float %wlo_u0, float %xl_u4_0, float %au4)
  %xh_u4_0 = extractelement <4 x float> %vhi_4, i32 0
  %p_u4_hi0 = call float @llvm.fma.f32(float %whi_u0, float %xh_u4_0, float %p_u4_lo0)
  %xl_u4_1 = extractelement <4 x float> %vlo_4, i32 1
  %p_u4_lo1 = call float @llvm.fma.f32(float %wlo_u1, float %xl_u4_1, float %p_u4_hi0)
  %xh_u4_1 = extractelement <4 x float> %vhi_4, i32 1
  %p_u4_hi1 = call float @llvm.fma.f32(float %whi_u1, float %xh_u4_1, float %p_u4_lo1)
  %xl_u4_2 = extractelement <4 x float> %vlo_4, i32 2
  %p_u4_lo2 = call float @llvm.fma.f32(float %wlo_u2, float %xl_u4_2, float %p_u4_hi1)
  %xh_u4_2 = extractelement <4 x float> %vhi_4, i32 2
  %p_u4_hi2 = call float @llvm.fma.f32(float %whi_u2, float %xh_u4_2, float %p_u4_lo2)
  %xl_u4_3 = extractelement <4 x float> %vlo_4, i32 3
  %p_u4_lo3 = call float @llvm.fma.f32(float %wlo_u3, float %xl_u4_3, float %p_u4_hi2)
  %xh_u4_3 = extractelement <4 x float> %vhi_4, i32 3
  %au4_f = call float @llvm.fma.f32(float %whi_u3, float %xh_u4_3, float %p_u4_lo3)
  %xl_u5_0 = extractelement <4 x float> %vlo_5, i32 0
  %p_u5_lo0 = call float @llvm.fma.f32(float %wlo_u0, float %xl_u5_0, float %au5)
  %xh_u5_0 = extractelement <4 x float> %vhi_5, i32 0
  %p_u5_hi0 = call float @llvm.fma.f32(float %whi_u0, float %xh_u5_0, float %p_u5_lo0)
  %xl_u5_1 = extractelement <4 x float> %vlo_5, i32 1
  %p_u5_lo1 = call float @llvm.fma.f32(float %wlo_u1, float %xl_u5_1, float %p_u5_hi0)
  %xh_u5_1 = extractelement <4 x float> %vhi_5, i32 1
  %p_u5_hi1 = call float @llvm.fma.f32(float %whi_u1, float %xh_u5_1, float %p_u5_lo1)
  %xl_u5_2 = extractelement <4 x float> %vlo_5, i32 2
  %p_u5_lo2 = call float @llvm.fma.f32(float %wlo_u2, float %xl_u5_2, float %p_u5_hi1)
  %xh_u5_2 = extractelement <4 x float> %vhi_5, i32 2
  %p_u5_hi2 = call float @llvm.fma.f32(float %whi_u2, float %xh_u5_2, float %p_u5_lo2)
  %xl_u5_3 = extractelement <4 x float> %vlo_5, i32 3
  %p_u5_lo3 = call float @llvm.fma.f32(float %wlo_u3, float %xl_u5_3, float %p_u5_hi2)
  %xh_u5_3 = extractelement <4 x float> %vhi_5, i32 3
  %au5_f = call float @llvm.fma.f32(float %whi_u3, float %xh_u5_3, float %p_u5_lo3)
  %xl_u6_0 = extractelement <4 x float> %vlo_6, i32 0
  %p_u6_lo0 = call float @llvm.fma.f32(float %wlo_u0, float %xl_u6_0, float %au6)
  %xh_u6_0 = extractelement <4 x float> %vhi_6, i32 0
  %p_u6_hi0 = call float @llvm.fma.f32(float %whi_u0, float %xh_u6_0, float %p_u6_lo0)
  %xl_u6_1 = extractelement <4 x float> %vlo_6, i32 1
  %p_u6_lo1 = call float @llvm.fma.f32(float %wlo_u1, float %xl_u6_1, float %p_u6_hi0)
  %xh_u6_1 = extractelement <4 x float> %vhi_6, i32 1
  %p_u6_hi1 = call float @llvm.fma.f32(float %whi_u1, float %xh_u6_1, float %p_u6_lo1)
  %xl_u6_2 = extractelement <4 x float> %vlo_6, i32 2
  %p_u6_lo2 = call float @llvm.fma.f32(float %wlo_u2, float %xl_u6_2, float %p_u6_hi1)
  %xh_u6_2 = extractelement <4 x float> %vhi_6, i32 2
  %p_u6_hi2 = call float @llvm.fma.f32(float %whi_u2, float %xh_u6_2, float %p_u6_lo2)
  %xl_u6_3 = extractelement <4 x float> %vlo_6, i32 3
  %p_u6_lo3 = call float @llvm.fma.f32(float %wlo_u3, float %xl_u6_3, float %p_u6_hi2)
  %xh_u6_3 = extractelement <4 x float> %vhi_6, i32 3
  %au6_f = call float @llvm.fma.f32(float %whi_u3, float %xh_u6_3, float %p_u6_lo3)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %reduce

reduce:
  %sg0 = call float @w10_wave_sum(float %ag0_f)
  %su0 = call float @w10_wave_sum(float %au0_f)
  %sg1 = call float @w10_wave_sum(float %ag1_f)
  %su1 = call float @w10_wave_sum(float %au1_f)
  %sg2 = call float @w10_wave_sum(float %ag2_f)
  %su2 = call float @w10_wave_sum(float %au2_f)
  %sg3 = call float @w10_wave_sum(float %ag3_f)
  %su3 = call float @w10_wave_sum(float %au3_f)
  %sg4 = call float @w10_wave_sum(float %ag4_f)
  %su4 = call float @w10_wave_sum(float %au4_f)
  %sg5 = call float @w10_wave_sum(float %ag5_f)
  %su5 = call float @w10_wave_sum(float %au5_f)
  %sg6 = call float @w10_wave_sum(float %ag6_f)
  %su6 = call float @w10_wave_sum(float %au6_f)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit
store:
  %nlim = fneg float %limit
  br i1 %b0_ok, label %st_0, label %sn_0
st_0:
  %gc_0  = call float @llvm.minnum.f32(float %sg0, float %limit)
  %u1_0  = call float @llvm.maxnum.f32(float %su0, float %nlim)
  %uc_0  = call float @llvm.minnum.f32(float %u1_0, float %limit)
  %ng_0  = fneg float %gc_0
  %ngl_0 = fmul float %ng_0, 0x3FF7154760000000
  %ex_0  = call float @llvm.exp2.f32(float %ngl_0)
  %den_0 = fadd float %ex_0, 1.000000e+00
  %sig_0 = fdiv float 1.000000e+00, %den_0
  %sil_0 = fmul float %gc_0, %sig_0
  %out_0 = fmul float %sil_0, %uc_0
  %mo_0  = mul i64 0, %M64
  %mi_0  = add i64 %mo_0, %row64
  %pm_0  = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %mi_0
  store float %out_0, ptr addrspace(1) %pm_0, align 4
  br label %sn_0
sn_0:
  br i1 %b1_ok, label %st_1, label %sn_1
st_1:
  %gc_1  = call float @llvm.minnum.f32(float %sg1, float %limit)
  %u1_1  = call float @llvm.maxnum.f32(float %su1, float %nlim)
  %uc_1  = call float @llvm.minnum.f32(float %u1_1, float %limit)
  %ng_1  = fneg float %gc_1
  %ngl_1 = fmul float %ng_1, 0x3FF7154760000000
  %ex_1  = call float @llvm.exp2.f32(float %ngl_1)
  %den_1 = fadd float %ex_1, 1.000000e+00
  %sig_1 = fdiv float 1.000000e+00, %den_1
  %sil_1 = fmul float %gc_1, %sig_1
  %out_1 = fmul float %sil_1, %uc_1
  %mo_1  = mul i64 1, %M64
  %mi_1  = add i64 %mo_1, %row64
  %pm_1  = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %mi_1
  store float %out_1, ptr addrspace(1) %pm_1, align 4
  br label %sn_1
sn_1:
  br i1 %b2_ok, label %st_2, label %sn_2
st_2:
  %gc_2  = call float @llvm.minnum.f32(float %sg2, float %limit)
  %u1_2  = call float @llvm.maxnum.f32(float %su2, float %nlim)
  %uc_2  = call float @llvm.minnum.f32(float %u1_2, float %limit)
  %ng_2  = fneg float %gc_2
  %ngl_2 = fmul float %ng_2, 0x3FF7154760000000
  %ex_2  = call float @llvm.exp2.f32(float %ngl_2)
  %den_2 = fadd float %ex_2, 1.000000e+00
  %sig_2 = fdiv float 1.000000e+00, %den_2
  %sil_2 = fmul float %gc_2, %sig_2
  %out_2 = fmul float %sil_2, %uc_2
  %mo_2  = mul i64 2, %M64
  %mi_2  = add i64 %mo_2, %row64
  %pm_2  = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %mi_2
  store float %out_2, ptr addrspace(1) %pm_2, align 4
  br label %sn_2
sn_2:
  br i1 %b3_ok, label %st_3, label %sn_3
st_3:
  %gc_3  = call float @llvm.minnum.f32(float %sg3, float %limit)
  %u1_3  = call float @llvm.maxnum.f32(float %su3, float %nlim)
  %uc_3  = call float @llvm.minnum.f32(float %u1_3, float %limit)
  %ng_3  = fneg float %gc_3
  %ngl_3 = fmul float %ng_3, 0x3FF7154760000000
  %ex_3  = call float @llvm.exp2.f32(float %ngl_3)
  %den_3 = fadd float %ex_3, 1.000000e+00
  %sig_3 = fdiv float 1.000000e+00, %den_3
  %sil_3 = fmul float %gc_3, %sig_3
  %out_3 = fmul float %sil_3, %uc_3
  %mo_3  = mul i64 3, %M64
  %mi_3  = add i64 %mo_3, %row64
  %pm_3  = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %mi_3
  store float %out_3, ptr addrspace(1) %pm_3, align 4
  br label %sn_3
sn_3:
  br i1 %b4_ok, label %st_4, label %sn_4
st_4:
  %gc_4  = call float @llvm.minnum.f32(float %sg4, float %limit)
  %u1_4  = call float @llvm.maxnum.f32(float %su4, float %nlim)
  %uc_4  = call float @llvm.minnum.f32(float %u1_4, float %limit)
  %ng_4  = fneg float %gc_4
  %ngl_4 = fmul float %ng_4, 0x3FF7154760000000
  %ex_4  = call float @llvm.exp2.f32(float %ngl_4)
  %den_4 = fadd float %ex_4, 1.000000e+00
  %sig_4 = fdiv float 1.000000e+00, %den_4
  %sil_4 = fmul float %gc_4, %sig_4
  %out_4 = fmul float %sil_4, %uc_4
  %mo_4  = mul i64 4, %M64
  %mi_4  = add i64 %mo_4, %row64
  %pm_4  = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %mi_4
  store float %out_4, ptr addrspace(1) %pm_4, align 4
  br label %sn_4
sn_4:
  br i1 %b5_ok, label %st_5, label %sn_5
st_5:
  %gc_5  = call float @llvm.minnum.f32(float %sg5, float %limit)
  %u1_5  = call float @llvm.maxnum.f32(float %su5, float %nlim)
  %uc_5  = call float @llvm.minnum.f32(float %u1_5, float %limit)
  %ng_5  = fneg float %gc_5
  %ngl_5 = fmul float %ng_5, 0x3FF7154760000000
  %ex_5  = call float @llvm.exp2.f32(float %ngl_5)
  %den_5 = fadd float %ex_5, 1.000000e+00
  %sig_5 = fdiv float 1.000000e+00, %den_5
  %sil_5 = fmul float %gc_5, %sig_5
  %out_5 = fmul float %sil_5, %uc_5
  %mo_5  = mul i64 5, %M64
  %mi_5  = add i64 %mo_5, %row64
  %pm_5  = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %mi_5
  store float %out_5, ptr addrspace(1) %pm_5, align 4
  br label %sn_5
sn_5:
  br i1 %b6_ok, label %st_6, label %sn_6
st_6:
  %gc_6  = call float @llvm.minnum.f32(float %sg6, float %limit)
  %u1_6  = call float @llvm.maxnum.f32(float %su6, float %nlim)
  %uc_6  = call float @llvm.minnum.f32(float %u1_6, float %limit)
  %ng_6  = fneg float %gc_6
  %ngl_6 = fmul float %ng_6, 0x3FF7154760000000
  %ex_6  = call float @llvm.exp2.f32(float %ngl_6)
  %den_6 = fadd float %ex_6, 1.000000e+00
  %sig_6 = fdiv float 1.000000e+00, %den_6
  %sil_6 = fmul float %gc_6, %sig_6
  %out_6 = fmul float %sil_6, %uc_6
  %mo_6  = mul i64 6, %M64
  %mi_6  = add i64 %mo_6, %row64
  %pm_6  = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %mi_6
  store float %out_6, ptr addrspace(1) %pm_6, align 4
  br label %sn_6
sn_6:
  br label %exit
exit:
  ret void
}
