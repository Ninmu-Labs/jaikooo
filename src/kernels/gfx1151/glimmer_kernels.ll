; jaikooo-glimmer — Bare-Metal Wave32 gfx1151 (RDNA 3.5) Kernels for Meta Muse Glimmer 1.5 (30B Dense + DFlash-2)
; Zero scratch spills, Lossless G256 Split-Stream INT4 (ZERO ones-dot4/ones-WMMA via precomputed x_sum256),
; RDNA 3.5 INT8 WMMA 32Mx64N, 3:1 SWA-2048 Ring + Global NoPE GQA FlashAttention + Fused Sigmoid Gate, Native GPU DFlash-2.
; Ninmu Labs — MIT License

target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

@lds_red8 = internal addrspace(3) global [8 x float] undef, align 16
@lds_am_v = internal addrspace(3) global [8 x float] undef, align 16
@lds_am_i = internal addrspace(3) global [8 x i32]   undef, align 16
@lds_lm_v = internal addrspace(3) global [64 x float] undef, align 16
@lds_lm_i = internal addrspace(3) global [64 x i32]   undef, align 16
@glim_fk  = internal addrspace(3) global [32 x [136 x half]] undef, align 16
@glim_fvt = internal addrspace(3) global [128 x [40 x half]] undef, align 16

define internal i64 @x16_i8_off(i32 %b, i32 %blk, i32 %nblk, i32 %k256) alwaysinline {
  %mt   = lshr i32 %b, 4
  %ml   = and i32 %b, 15
  %mt64 = zext i32 %mt to i64
  %ml64 = zext i32 %ml to i64
  %nb64 = zext i32 %nblk to i64
  %bk64 = zext i32 %blk to i64
  %tb0  = mul i64 %mt64, %nb64
  %tb   = add i64 %tb0, %bk64
  %tb12 = shl i64 %tb, 12
  %c16  = lshr i32 %k256, 4
  %o16  = and i32 %k256, 15
  %c64  = zext i32 %c16 to i64
  %o64  = zext i32 %o16 to i64
  %c256 = shl i64 %c64, 8
  %m16  = shl i64 %ml64, 4
  %t0   = add i64 %tb12, %c256
  %t1   = add i64 %t0, %m16
  %res  = add i64 %t1, %o64
  ret i64 %res
}

define internal i64 @x16_sc_off(i32 %b, i32 %blk, i32 %nblk) alwaysinline {
  %mt   = lshr i32 %b, 4
  %ml   = and i32 %b, 15
  %mt64 = zext i32 %mt to i64
  %ml64 = zext i32 %ml to i64
  %nb64 = zext i32 %nblk to i64
  %bk64 = zext i32 %blk to i64
  %tb0  = mul i64 %mt64, %nb64
  %tb   = add i64 %tb0, %bk64
  %tb4  = shl i64 %tb, 4
  %res  = add i64 %tb4, %ml64
  ret i64 %res
}

define internal i32 @w32_sum_i32(i32 %val) alwaysinline {
  %s1  = call i32 @llvm.amdgcn.ds.swizzle(i32 %val, i32 1055)
  %v1  = add i32 %val, %s1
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

define internal float @w32_sum(float %val) alwaysinline {
  %i0  = bitcast float %val to i32
  %s1  = call i32 @llvm.amdgcn.ds.swizzle(i32 %i0, i32 1055)
  %f1  = bitcast i32 %s1 to float
  %v1  = fadd float %val, %f1
  %i1  = bitcast float %v1 to i32
  %s2  = call i32 @llvm.amdgcn.ds.swizzle(i32 %i1, i32 2079)
  %f2  = bitcast i32 %s2 to float
  %v2  = fadd float %v1, %f2
  %i2  = bitcast float %v2 to i32
  %s4  = call i32 @llvm.amdgcn.ds.swizzle(i32 %i2, i32 4127)
  %f4  = bitcast i32 %s4 to float
  %v4  = fadd float %v2, %f4
  %i4  = bitcast float %v4 to i32
  %s8  = call i32 @llvm.amdgcn.ds.swizzle(i32 %i4, i32 8223)
  %f8  = bitcast i32 %s8 to float
  %v8  = fadd float %v4, %f8
  %i8  = bitcast float %v8 to i32
  %s16 = call i32 @llvm.amdgcn.permlanex16(i32 %i8, i32 %i8, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %f16 = bitcast i32 %s16 to float
  %v16 = fadd float %v8, %f16
  ret float %v16
}

define internal float @w32_max(float %val) alwaysinline {
  %i0  = bitcast float %val to i32
  %s1  = call i32 @llvm.amdgcn.ds.swizzle(i32 %i0, i32 1055)
  %f1  = bitcast i32 %s1 to float
  %v1  = call float @llvm.maxnum.f32(float %val, float %f1)
  %i1  = bitcast float %v1 to i32
  %s2  = call i32 @llvm.amdgcn.ds.swizzle(i32 %i1, i32 2079)
  %f2  = bitcast i32 %s2 to float
  %v2  = call float @llvm.maxnum.f32(float %v1, float %f2)
  %i2  = bitcast float %v2 to i32
  %s4  = call i32 @llvm.amdgcn.ds.swizzle(i32 %i2, i32 4127)
  %f4  = bitcast i32 %s4 to float
  %v4  = call float @llvm.maxnum.f32(float %v2, float %f4)
  %i4  = bitcast float %v4 to i32
  %s8  = call i32 @llvm.amdgcn.ds.swizzle(i32 %i4, i32 8223)
  %f8  = bitcast i32 %s8 to float
  %v8  = call float @llvm.maxnum.f32(float %v4, float %f8)
  %i8  = bitcast float %v8 to i32
  %s16 = call i32 @llvm.amdgcn.permlanex16(i32 %i8, i32 %i8, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %f16 = bitcast i32 %s16 to float
  %v16 = call float @llvm.maxnum.f32(float %v8, float %f16)
  ret float %v16
}

define internal i32 @w32_umin(i32 %v) alwaysinline {
  %m1  = call i32 @llvm.amdgcn.ds.swizzle(i32 %v, i32 1055)
  %c1  = call i32 @llvm.umin.i32(i32 %v, i32 %m1)
  %m2  = call i32 @llvm.amdgcn.ds.swizzle(i32 %c1, i32 2079)
  %c2  = call i32 @llvm.umin.i32(i32 %c1, i32 %m2)
  %m4  = call i32 @llvm.amdgcn.ds.swizzle(i32 %c2, i32 4127)
  %c4  = call i32 @llvm.umin.i32(i32 %c2, i32 %m4)
  %m8  = call i32 @llvm.amdgcn.ds.swizzle(i32 %c4, i32 8223)
  %c8  = call i32 @llvm.umin.i32(i32 %c4, i32 %m8)
  %m16 = call i32 @llvm.amdgcn.permlanex16(i32 %c8, i32 %c8, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %c16 = call i32 @llvm.umin.i32(i32 %c8, i32 %m16)
  ret i32 %c16
}

define internal void @wg_barrier() alwaysinline {
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  ret void
}

define internal float @lds_max8() alwaysinline {
  %l0 = load float, ptr addrspace(3) @lds_am_v, align 16
  %l1 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i64 0, i64 1), align 4
  %l2 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i64 0, i64 2), align 4
  %l3 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i64 0, i64 3), align 4
  %l4 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i64 0, i64 4), align 4
  %l5 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i64 0, i64 5), align 4
  %l6 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i64 0, i64 6), align 4
  %l7 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i64 0, i64 7), align 4
  %a0 = call float @llvm.maxnum.f32(float %l0, float %l1)
  %a1 = call float @llvm.maxnum.f32(float %l2, float %l3)
  %a2 = call float @llvm.maxnum.f32(float %l4, float %l5)
  %a3 = call float @llvm.maxnum.f32(float %l6, float %l7)
  %b0 = call float @llvm.maxnum.f32(float %a0, float %a1)
  %b1 = call float @llvm.maxnum.f32(float %a2, float %a3)
  %r  = call float @llvm.maxnum.f32(float %b0, float %b1)
  ret float %r
}

define internal float @lds_sum8() alwaysinline {
  %l0 = load float, ptr addrspace(3) @lds_red8, align 16
  %l1 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 1), align 4
  %l2 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 2), align 4
  %l3 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 3), align 4
  %l4 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 4), align 4
  %l5 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 5), align 4
  %l6 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 6), align 4
  %l7 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 7), align 4
  %a0 = fadd float %l0, %l1
  %a1 = fadd float %l2, %l3
  %a2 = fadd float %l4, %l5
  %a3 = fadd float %l6, %l7
  %b0 = fadd float %a0, %a1
  %b1 = fadd float %a2, %a3
  %r  = fadd float %b0, %b1
  ret float %r
}

define internal float @exp_f32(float %x) alwaysinline {
  %xl = fmul float %x, 0x3FF7154760000000
  %e  = call float @llvm.exp2.f32(float %xl)
  ret float %e
}

define internal float @sig_f32(float %x) alwaysinline {
  %nx = fneg float %x
  %ex = call float @exp_f32(float %nx)
  %dn = fadd float 1.0, %ex
  %r  = fdiv float 1.0, %dn
  ret float %r
}

define internal float @silu_f32(float %x) alwaysinline {
  %s = call float @sig_f32(float %x)
  %r = fmul float %x, %s
  ret float %r
}

define internal float @tanh_f32(float %x) alwaysinline {
  %ax  = call float @llvm.fabs.f32(float %x)
  %hi  = fcmp ogt float %ax, 10.0
  %axc = select i1 %hi, float 10.0, float %ax
  %m2  = fmul float %axc, -2.0
  %e   = call float @exp_f32(float %m2)
  %num = fsub float 1.0, %e
  %den = fadd float 1.0, %e
  %q   = fdiv float %num, %den
  %mag = select i1 %hi, float 1.0, float %q
  %neg = fcmp olt float %x, 0.0
  %nm  = fneg float %mag
  %r   = select i1 %neg, float %nm, float %mag
  ret float %r
}

define internal float @bf16_to_f32(i16 %h) alwaysinline {
  %u0 = zext i16 %h to i32
  %u1 = shl i32 %u0, 16
  %f  = bitcast i32 %u1 to float
  ret float %f
}

; 1. glim_embed_norm_w32 — Grid: B * 256, WG: 256
define amdgpu_kernel void @glim_embed_norm_w32(
    ptr addrspace(1) noalias readonly %w_nib,
    ptr addrspace(1) noalias readonly %w_scmn,
    ptr addrspace(1) noalias readonly %tok_ids,
    ptr addrspace(1) noalias writeonly %out,
    i32 %D, i32 %B, float %eps, i32 %do_norm) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %b   = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok  = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %exit

work:
  %wave   = lshr i32 %tid, 5
  %lane   = and i32 %tid, 31
  %b64    = zext i32 %b to i64
  %pt     = getelementptr inbounds i32, ptr addrspace(1) %tok_ids, i64 %b64
  %tok    = load i32, ptr addrspace(1) %pt, align 4
  %tok64  = zext i32 %tok to i64
  %D64    = zext i32 %D to i64
  %nblk   = lshr i32 %D, 8
  %nblk64 = zext i32 %nblk to i64
  %halfD  = lshr i64 %D64, 1
  %nib_r  = mul i64 %tok64, %halfD
  %sc_r   = mul i64 %tok64, %nblk64
  %out_r  = mul i64 %b64, %D64
  %p_out  = getelementptr inbounds float, ptr addrspace(1) %out, i64 %out_r

  %g      = lshr i32 %tid, 6
  %sub    = and i32 %wave, 1
  %g32    = shl i32 %g, 5
  %qoff   = add i32 %g32, %lane
  %qoff64 = zext i32 %qoff to i64
  %shft   = shl i32 %sub, 2
  %tid64  = zext i32 %tid to i64
  br label %loop1

loop1:
  %blk   = phi i32 [ 0, %work ], [ %blk_n, %loop1 ]
  %ss    = phi float [ 0.0, %work ], [ %ss_n, %loop1 ]
  %blk64 = zext i32 %blk to i64
  %nb_o  = shl i64 %blk64, 7
  %nb_i  = add i64 %nib_r, %nb_o
  %nb_p  = add i64 %nb_i, %qoff64
  %pq    = getelementptr inbounds i8, ptr addrspace(1) %w_nib, i64 %nb_p
  %qb    = load i8, ptr addrspace(1) %pq, align 1
  %q32   = zext i8 %qb to i32
  %qs    = lshr i32 %q32, %shft
  %qn    = and i32 %qs, 15
  %qf    = uitofp i32 %qn to float

  %si    = add i64 %sc_r, %blk64
  %psm   = getelementptr inbounds <2 x half>, ptr addrspace(1) %w_scmn, i64 %si
  %smh   = load <2 x half>, ptr addrspace(1) %psm, align 4
  %sm    = fpext <2 x half> %smh to <2 x float>
  %sc    = extractelement <2 x float> %sm, i32 0
  %mn    = extractelement <2 x float> %sm, i32 1
  %val   = call float @llvm.fma.f32(float %sc, float %qf, float %mn)

  %d_o   = shl i64 %blk64, 8
  %d_i   = add i64 %d_o, %tid64
  %po    = getelementptr inbounds float, ptr addrspace(1) %p_out, i64 %d_i
  store float %val, ptr addrspace(1) %po, align 4

  %ss_n  = call float @llvm.fma.f32(float %val, float %val, float %ss)
  %blk_n = add i32 %blk, 1
  %more  = icmp ult i32 %blk_n, %nblk
  br i1 %more, label %loop1, label %after1

after1:
  %need_n = icmp ne i32 %do_norm, 0
  br i1 %need_n, label %norm_red, label %exit

norm_red:
  %wsum = call float @w32_sum(float %ss_n)
  %is0  = icmp eq i32 %lane, 0
  br i1 %is0, label %st_lds, label %sync_lds

st_lds:
  %w64 = zext i32 %wave to i64
  %pl  = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 %w64
  store float %wsum, ptr addrspace(3) %pl, align 4
  br label %sync_lds

sync_lds:
  call void @wg_barrier()
  %tot = call float @lds_sum8()
  %Df  = uitofp i32 %D to float
  %ms  = fdiv float %tot, %Df
  %mse = fadd float %ms, %eps
  %sq  = call float @llvm.sqrt.f32(float %mse)
  %inv = fdiv float 1.0, %sq
  br label %loop2

loop2:
  %k2    = phi i32 [ %tid, %sync_lds ], [ %k2_n, %loop2 ]
  %k2_64 = zext i32 %k2 to i64
  %p2    = getelementptr inbounds float, ptr addrspace(1) %p_out, i64 %k2_64
  %v2    = load float, ptr addrspace(1) %p2, align 4
  %nv    = fmul float %v2, %inv
  store float %nv, ptr addrspace(1) %p2, align 4
  %k2_n  = add i32 %k2, 256
  %m2    = icmp ult i32 %k2_n, %D
  br i1 %m2, label %loop2, label %exit

exit:
  ret void
}

; 2. glim_rmsnorm_w32 — Grid: B * 256, WG: 256
define amdgpu_kernel void @glim_rmsnorm_w32(
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias readonly %w,
    ptr addrspace(1) noalias writeonly %out,
    i32 %D, i32 %B, float %eps) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %b   = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok  = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %exit

work:
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %b64  = zext i32 %b to i64
  %D64  = zext i32 %D to i64
  %base = mul i64 %b64, %D64
  %px   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %base
  %po   = getelementptr inbounds float, ptr addrspace(1) %out, i64 %base
  br label %l1

l1:
  %i    = phi i32 [ %tid, %work ], [ %i_n, %l1 ]
  %ss   = phi float [ 0.0, %work ], [ %ss_n, %l1 ]
  %i64  = zext i32 %i to i64
  %p    = getelementptr inbounds float, ptr addrspace(1) %px, i64 %i64
  %v    = load float, ptr addrspace(1) %p, align 4
  %ss_n = call float @llvm.fma.f32(float %v, float %v, float %ss)
  %i_n  = add i32 %i, 256
  %m1   = icmp ult i32 %i_n, %D
  br i1 %m1, label %l1, label %red

red:
  %ws  = call float @w32_sum(float %ss_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %st, label %syn

st:
  %w64 = zext i32 %wave to i64
  %pl  = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 %w64
  store float %ws, ptr addrspace(3) %pl, align 4
  br label %syn

syn:
  call void @wg_barrier()
  %tot = call float @lds_sum8()
  %Df  = uitofp i32 %D to float
  %ms  = fdiv float %tot, %Df
  %mse = fadd float %ms, %eps
  %sq  = call float @llvm.sqrt.f32(float %mse)
  %inv = fdiv float 1.0, %sq
  br label %l2

l2:
  %j   = phi i32 [ %tid, %syn ], [ %j_n, %l2 ]
  %j64 = zext i32 %j to i64
  %pjx = getelementptr inbounds float, ptr addrspace(1) %px, i64 %j64
  %pjw = getelementptr inbounds float, ptr addrspace(1) %w,  i64 %j64
  %pjo = getelementptr inbounds float, ptr addrspace(1) %po, i64 %j64
  %vx  = load float, ptr addrspace(1) %pjx, align 4
  %vw  = load float, ptr addrspace(1) %pjw, align 4
  %s1  = fmul float %vx, %inv
  %s2  = fmul float %s1, %vw
  store float %s2, ptr addrspace(1) %pjo, align 4
  %j_n = add i32 %j, 256
  %m2  = icmp ult i32 %j_n, %D
  br i1 %m2, label %l2, label %exit

exit:
  ret void
}

; 3. glim_postnorm_add_w32 — resid += rms_norm(sub, w_post, eps=1e-8)
define amdgpu_kernel void @glim_postnorm_add_w32(
    ptr addrspace(1) noalias readonly %sub,
    ptr addrspace(1) noalias readonly %w_post,
    ptr addrspace(1) %resid,
    i32 %D, i32 %B, float %eps) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %b   = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok  = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %exit

work:
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %b64  = zext i32 %b to i64
  %D64  = zext i32 %D to i64
  %base = mul i64 %b64, %D64
  %ps   = getelementptr inbounds float, ptr addrspace(1) %sub,   i64 %base
  %pr   = getelementptr inbounds float, ptr addrspace(1) %resid, i64 %base
  br label %l1

l1:
  %i    = phi i32 [ %tid, %work ], [ %i_n, %l1 ]
  %ss   = phi float [ 0.0, %work ], [ %ss_n, %l1 ]
  %i64  = zext i32 %i to i64
  %p    = getelementptr inbounds float, ptr addrspace(1) %ps, i64 %i64
  %v    = load float, ptr addrspace(1) %p, align 4
  %ss_n = call float @llvm.fma.f32(float %v, float %v, float %ss)
  %i_n  = add i32 %i, 256
  %m1   = icmp ult i32 %i_n, %D
  br i1 %m1, label %l1, label %red

red:
  %ws  = call float @w32_sum(float %ss_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %st, label %syn

st:
  %w64 = zext i32 %wave to i64
  %pl  = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 %w64
  store float %ws, ptr addrspace(3) %pl, align 4
  br label %syn

syn:
  call void @wg_barrier()
  %tot = call float @lds_sum8()
  %Df  = uitofp i32 %D to float
  %ms  = fdiv float %tot, %Df
  %mse = fadd float %ms, %eps
  %sq  = call float @llvm.sqrt.f32(float %mse)
  %inv = fdiv float 1.0, %sq
  br label %l2

l2:
  %j   = phi i32 [ %tid, %syn ], [ %j_n, %l2 ]
  %j64 = zext i32 %j to i64
  %pjs = getelementptr inbounds float, ptr addrspace(1) %ps,     i64 %j64
  %pjw = getelementptr inbounds float, ptr addrspace(1) %w_post, i64 %j64
  %pjr = getelementptr inbounds float, ptr addrspace(1) %pr,     i64 %j64
  %vs  = load float, ptr addrspace(1) %pjs, align 4
  %vw  = load float, ptr addrspace(1) %pjw, align 4
  %vr  = load float, ptr addrspace(1) %pjr, align 4
  %sc  = fmul float %vs, %inv
  %nw  = call float @llvm.fma.f32(float %sc, float %vw, float %vr)
  store float %nw, ptr addrspace(1) %pjr, align 4
  %j_n = add i32 %j, 256
  %m2  = icmp ult i32 %j_n, %D
  br i1 %m2, label %l2, label %exit

exit:
  ret void
}

; 4. glim_quant_q8_32_w32 — 16M-Tiled Coalesced Q8_256 + x_sum256
define amdgpu_kernel void @glim_quant_q8_32_w32(
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias writeonly %x_i8,
    ptr addrspace(1) noalias writeonly %x_sc,
    ptr addrspace(1) noalias writeonly %x_sum256,
    i32 %tot_blk256, i32 %nblk) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok  = icmp ult i32 %gid, %tot_blk256
  br i1 %ok, label %work, label %exit

work:
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %b_i   = udiv i32 %gid, %nblk
  %blk_i = urem i32 %gid, %nblk
  %gid64 = zext i32 %gid to i64
  %tid64 = zext i32 %tid to i64
  %base  = shl i64 %gid64, 8
  %idx   = add i64 %base, %tid64
  %px    = getelementptr inbounds float, ptr addrspace(1) %x, i64 %idx
  %v     = load float, ptr addrspace(1) %px, align 4

  %av    = call float @llvm.fabs.f32(float %v)
  %wmax  = call float @w32_max(float %av)
  %is0   = icmp eq i32 %lane, 0
  br i1 %is0, label %st_m, label %syn_m

st_m:
  %w64a = zext i32 %wave to i64
  %pm   = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v, i64 0, i64 %w64a
  store float %wmax, ptr addrspace(3) %pm, align 4
  br label %syn_m

syn_m:
  call void @wg_barrier()
  %amax  = call float @lds_max8()
  %sc    = fmul float %amax, 0x3F80204080000000
  %pos   = fcmp ogt float %amax, 0.0
  %inv0  = fdiv float 127.0, %amax
  %inv   = select i1 %pos, float %inv0, float 0.0
  %qf    = fmul float %v, %inv
  %qr    = call float @llvm.rint.f32(float %qf)
  %qc1   = call float @llvm.maxnum.f32(float %qr, float -127.0)
  %qc2   = call float @llvm.minnum.f32(float %qc1, float 127.0)
  %qi32  = fptosi float %qc2 to i32
  %qi8   = trunc i32 %qi32 to i8
  %xi_o  = call i64 @x16_i8_off(i32 %b_i, i32 %blk_i, i32 %nblk, i32 %tid)
  %pi8   = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %xi_o
  store i8 %qi8, ptr addrspace(1) %pi8, align 1

  %qf_q  = sitofp i32 %qi32 to float
  %v_q   = fmul float %qf_q, %sc
  %wsum  = call float @w32_sum(float %v_q)
  br i1 %is0, label %st_w, label %syn

st_w:
  %w64 = zext i32 %wave to i64
  %pl  = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 %w64
  store float %wsum, ptr addrspace(3) %pl, align 4
  br label %syn

syn:
  call void @wg_barrier()
  %is_t0 = icmp eq i32 %tid, 0
  br i1 %is_t0, label %st_sum, label %exit

st_sum:
  %tot   = call float @lds_sum8()
  %xs_o  = call i64 @x16_sc_off(i32 %b_i, i32 %blk_i, i32 %nblk)
  %psc   = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs_o
  store float %sc, ptr addrspace(1) %psc, align 4
  %ps2   = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %xs_o
  store float %tot, ptr addrspace(1) %ps2, align 4
  br label %exit

exit:
  ret void
}

; 4b. glim_rmsnorm_quant_w32 — Fused RMSNorm + Optional FP32 Out + Q8_256 + x_sum256 (ZERO redundant DRAM reads!)
define amdgpu_kernel void @glim_rmsnorm_quant_w32(
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias readonly %w,
    ptr addrspace(1) noalias writeonly %y_out,
    ptr addrspace(1) noalias writeonly %x_i8,
    ptr addrspace(1) noalias writeonly %x_sc,
    ptr addrspace(1) noalias writeonly %x_sum256,
    i32 %D, i32 %B, float %eps) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %b   = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok  = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %exit

work:
  %wave   = lshr i32 %tid, 5
  %lane   = and i32 %tid, 31
  %b64    = zext i32 %b to i64
  %D64    = zext i32 %D to i64
  %base   = mul i64 %b64, %D64
  %px     = getelementptr inbounds float, ptr addrspace(1) %x, i64 %base
  %py_b   = getelementptr inbounds float, ptr addrspace(1) %y_out, i64 %base
  %has_y  = icmp ne ptr addrspace(1) %y_out, null
  %pi8_b  = getelementptr inbounds i8,    ptr addrspace(1) %x_i8, i64 %base
  %nblk   = lshr i32 %D, 8
  %nblk64 = zext i32 %nblk to i64
  %sb_off = mul i64 %b64, %nblk64
  %psc_b  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %sb_off
  %psu_b  = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %sb_off
  %is0    = icmp eq i32 %lane, 0
  %is_t0  = icmp eq i32 %tid, 0
  %w64    = zext i32 %wave to i64
  %tid64  = zext i32 %tid to i64
  br label %l1

l1:
  %i    = phi i32 [ %tid, %work ], [ %i_n, %l1 ]
  %ss   = phi float [ 0.0, %work ], [ %ss_n, %l1 ]
  %i64  = zext i32 %i to i64
  %p    = getelementptr inbounds float, ptr addrspace(1) %px, i64 %i64
  %v    = load float, ptr addrspace(1) %p, align 4
  %ss_n = call float @llvm.fma.f32(float %v, float %v, float %ss)
  %i_n  = add i32 %i, 256
  %m1   = icmp ult i32 %i_n, %D
  br i1 %m1, label %l1, label %red

red:
  %ws  = call float @w32_sum(float %ss_n)
  br i1 %is0, label %st_r, label %syn_r

st_r:
  %plr = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 %w64
  store float %ws, ptr addrspace(3) %plr, align 4
  br label %syn_r

syn_r:
  call void @wg_barrier()
  %tot_s = call float @lds_sum8()
  %Df    = uitofp i32 %D to float
  %ms    = fdiv float %tot_s, %Df
  %mse   = fadd float %ms, %eps
  %sq    = call float @llvm.sqrt.f32(float %mse)
  %inv_r = fdiv float 1.0, %sq
  br label %bloop

bloop:
  %blk   = phi i32 [ 0, %syn_r ], [ %blk_n, %bnext ]
  %blk64 = zext i32 %blk to i64
  %boff  = shl i64 %blk64, 8
  %idx   = add i64 %boff, %tid64
  %pjx   = getelementptr inbounds float, ptr addrspace(1) %px, i64 %idx
  %pjw   = getelementptr inbounds float, ptr addrspace(1) %w,  i64 %idx
  %vx    = load float, ptr addrspace(1) %pjx, align 4
  %vw    = load float, ptr addrspace(1) %pjw, align 4
  %s1    = fmul float %vx, %inv_r
  %nv    = fmul float %s1, %vw
  br i1 %has_y, label %st_y, label %after_y

st_y:
  %pjy   = getelementptr inbounds float, ptr addrspace(1) %py_b, i64 %idx
  store float %nv, ptr addrspace(1) %pjy, align 4
  br label %after_y

after_y:
  %av    = call float @llvm.fabs.f32(float %nv)
  %wmax  = call float @w32_max(float %av)
  br i1 %is0, label %st_m, label %syn_m

st_m:
  %pm = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v, i64 0, i64 %w64
  store float %wmax, ptr addrspace(3) %pm, align 4
  br label %syn_m

syn_m:
  call void @wg_barrier()
  %amax  = call float @lds_max8()
  %sc    = fmul float %amax, 0x3F80204080000000
  %pos   = fcmp ogt float %amax, 0.0
  %inv0  = fdiv float 127.0, %amax
  %invq  = select i1 %pos, float %inv0, float 0.0
  %qf    = fmul float %nv, %invq
  %qr    = call float @llvm.rint.f32(float %qf)
  %qc1   = call float @llvm.maxnum.f32(float %qr, float -127.0)
  %qc2   = call float @llvm.minnum.f32(float %qc1, float 127.0)
  %qi32  = fptosi float %qc2 to i32
  %qi8   = trunc i32 %qi32 to i8
  %xi_o  = call i64 @x16_i8_off(i32 %b, i32 %blk, i32 %nblk, i32 %tid)
  %pi8   = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %xi_o
  store i8 %qi8, ptr addrspace(1) %pi8, align 1

  %qf_q  = sitofp i32 %qi32 to float
  %v_q   = fmul float %qf_q, %sc
  %wsum  = call float @w32_sum(float %v_q)
  br i1 %is0, label %st_w, label %syn_w

st_w:
  %plw = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 %w64
  store float %wsum, ptr addrspace(3) %plw, align 4
  br label %syn_w

syn_w:
  call void @wg_barrier()
  br i1 %is_t0, label %st_blk, label %bnext

st_blk:
  %btot = call float @lds_sum8()
  %xs_o = call i64 @x16_sc_off(i32 %b, i32 %blk, i32 %nblk)
  %psc  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs_o
  store float %sc, ptr addrspace(1) %psc, align 4
  %psu  = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %xs_o
  store float %btot, ptr addrspace(1) %psu, align 4
  br label %bnext

bnext:
  %blk_n = add i32 %blk, 1
  %more  = icmp ult i32 %blk_n, %nblk
  br i1 %more, label %bloop, label %exit

exit:
  ret void
}

; 4c. glim_postnorm_add_rmsnorm_quant_w32 — Fused PostNorm+Resid (+ Optional Tap Copy) + Next RMSNorm + Q8_256
define amdgpu_kernel void @glim_postnorm_add_rmsnorm_quant_w32(
    ptr addrspace(1) noalias readonly %sub,
    ptr addrspace(1) noalias readonly %w_post,
    ptr addrspace(1) %resid,
    ptr addrspace(1) noalias readonly %w_next,
    ptr addrspace(1) noalias writeonly %x_i8,
    ptr addrspace(1) noalias writeonly %x_sc,
    ptr addrspace(1) noalias writeonly %x_sum256,
    ptr addrspace(1) %dst_taps,
    i32 %D, i32 %B, float %eps_post, float %eps_next, i32 %tap_idx, i32 %n_taps) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %b   = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok  = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %exit

work:
  %wave   = lshr i32 %tid, 5
  %lane   = and i32 %tid, 31
  %b64    = zext i32 %b to i64
  %D64    = zext i32 %D to i64
  %base   = mul i64 %b64, %D64
  %ps     = getelementptr inbounds float, ptr addrspace(1) %sub,   i64 %base
  %pr     = getelementptr inbounds float, ptr addrspace(1) %resid, i64 %base
  %pi8_b  = getelementptr inbounds i8,    ptr addrspace(1) %x_i8,  i64 %base
  %nblk   = lshr i32 %D, 8
  %nblk64 = zext i32 %nblk to i64
  %sb_off = mul i64 %b64, %nblk64
  %psc_b  = getelementptr inbounds float, ptr addrspace(1) %x_sc,     i64 %sb_off
  %psu_b  = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %sb_off
  %is0    = icmp eq i32 %lane, 0
  %is_t0  = icmp eq i32 %tid, 0
  %w64    = zext i32 %wave to i64
  %tid64  = zext i32 %tid to i64
  %do_tap = icmp ne i32 %n_taps, 0
  %bnt    = mul i32 %b, %n_taps
  %tslot  = add i32 %bnt, %tap_idx
  %tsl64  = zext i32 %tslot to i64
  %toff   = mul i64 %tsl64, %D64
  %ptap   = getelementptr inbounds float, ptr addrspace(1) %dst_taps, i64 %toff
  br label %l1

l1:
  %i    = phi i32 [ %tid, %work ], [ %i_n, %l1 ]
  %ss   = phi float [ 0.0, %work ], [ %ss_n, %l1 ]
  %i64  = zext i32 %i to i64
  %p    = getelementptr inbounds float, ptr addrspace(1) %ps, i64 %i64
  %v    = load float, ptr addrspace(1) %p, align 4
  %ss_n = call float @llvm.fma.f32(float %v, float %v, float %ss)
  %i_n  = add i32 %i, 256
  %m1   = icmp ult i32 %i_n, %D
  br i1 %m1, label %l1, label %red1

red1:
  %ws1 = call float @w32_sum(float %ss_n)
  br i1 %is0, label %st1, label %syn1

st1:
  %pl1 = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 %w64
  store float %ws1, ptr addrspace(3) %pl1, align 4
  br label %syn1

syn1:
  call void @wg_barrier()
  %tot1 = call float @lds_sum8()
  %Df   = uitofp i32 %D to float
  %ms1  = fdiv float %tot1, %Df
  %mse1 = fadd float %ms1, %eps_post
  %sq1  = call float @llvm.sqrt.f32(float %mse1)
  %inv1 = fdiv float 1.0, %sq1
  br label %l2

l2:
  %j    = phi i32 [ %tid, %syn1 ], [ %j_n, %l2_next ]
  %ss2  = phi float [ 0.0, %syn1 ], [ %ss2_n, %l2_next ]
  %j64  = zext i32 %j to i64
  %pjs  = getelementptr inbounds float, ptr addrspace(1) %ps,     i64 %j64
  %pjw  = getelementptr inbounds float, ptr addrspace(1) %w_post, i64 %j64
  %pjr  = getelementptr inbounds float, ptr addrspace(1) %pr,     i64 %j64
  %vs   = load float, ptr addrspace(1) %pjs, align 4
  %vw   = load float, ptr addrspace(1) %pjw, align 4
  %vr   = load float, ptr addrspace(1) %pjr, align 4
  %sc1  = fmul float %vs, %inv1
  %nw   = call float @llvm.fma.f32(float %sc1, float %vw, float %vr)
  store float %nw, ptr addrspace(1) %pjr, align 4
  br i1 %do_tap, label %wr_tap, label %l2_next

wr_tap:
  %pjt  = getelementptr inbounds float, ptr addrspace(1) %ptap, i64 %j64
  store float %nw, ptr addrspace(1) %pjt, align 4
  br label %l2_next

l2_next:
  %ss2_n = call float @llvm.fma.f32(float %nw, float %nw, float %ss2)
  %j_n   = add i32 %j, 256
  %m2    = icmp ult i32 %j_n, %D
  br i1 %m2, label %l2, label %red2

red2:
  %ws2 = call float @w32_sum(float %ss2_n)
  call void @wg_barrier()
  br i1 %is0, label %st2, label %syn2

st2:
  %pl2 = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 %w64
  store float %ws2, ptr addrspace(3) %pl2, align 4
  br label %syn2

syn2:
  call void @wg_barrier()
  %tot2  = call float @lds_sum8()
  %ms2   = fdiv float %tot2, %Df
  %mse2  = fadd float %ms2, %eps_next
  %sq2   = call float @llvm.sqrt.f32(float %mse2)
  %inv_r = fdiv float 1.0, %sq2
  %ir0   = insertelement <4 x float> undef, float %inv_r, i32 0
  %ir4   = shufflevector <4 x float> %ir0, <4 x float> undef, <4 x i32> zeroinitializer
  %l4    = shl nuw i32 %lane, 2
  %l4_64 = zext i32 %l4 to i64
  %l4B   = add nuw i32 %l4, 128
  %has_b = icmp ult i32 %wave, %nblk
  br i1 %has_b, label %bloop, label %exit

bloop:
  %blk   = phi i32 [ %wave, %syn2 ], [ %blk_n, %bnext ]
  %blk64 = zext i32 %blk to i64
  %boff  = shl nuw i64 %blk64, 8
  %idxA  = add nuw i64 %boff, %l4_64
  %idxB  = add nuw i64 %idxA, 128
  %pjxA  = getelementptr inbounds float, ptr addrspace(1) %pr,     i64 %idxA
  %pjxB  = getelementptr inbounds float, ptr addrspace(1) %pr,     i64 %idxB
  %pjwA  = getelementptr inbounds float, ptr addrspace(1) %w_next, i64 %idxA
  %pjwB  = getelementptr inbounds float, ptr addrspace(1) %w_next, i64 %idxB
  %vxA   = load <4 x float>, ptr addrspace(1) %pjxA, align 16
  %vxB   = load <4 x float>, ptr addrspace(1) %pjxB, align 16
  %vwA   = load <4 x float>, ptr addrspace(1) %pjwA, align 16
  %vwB   = load <4 x float>, ptr addrspace(1) %pjwB, align 16
  %s1A   = fmul <4 x float> %vxA, %ir4
  %s1B   = fmul <4 x float> %vxB, %ir4
  %nvA   = fmul <4 x float> %s1A, %vwA
  %nvB   = fmul <4 x float> %s1B, %vwB

  %nA0   = extractelement <4 x float> %nvA, i32 0
  %nA1   = extractelement <4 x float> %nvA, i32 1
  %nA2   = extractelement <4 x float> %nvA, i32 2
  %nA3   = extractelement <4 x float> %nvA, i32 3
  %nB0   = extractelement <4 x float> %nvB, i32 0
  %nB1   = extractelement <4 x float> %nvB, i32 1
  %nB2   = extractelement <4 x float> %nvB, i32 2
  %nB3   = extractelement <4 x float> %nvB, i32 3
  %aA0   = call float @llvm.fabs.f32(float %nA0)
  %aA1   = call float @llvm.fabs.f32(float %nA1)
  %aA2   = call float @llvm.fabs.f32(float %nA2)
  %aA3   = call float @llvm.fabs.f32(float %nA3)
  %aB0   = call float @llvm.fabs.f32(float %nB0)
  %aB1   = call float @llvm.fabs.f32(float %nB1)
  %aB2   = call float @llvm.fabs.f32(float %nB2)
  %aB3   = call float @llvm.fabs.f32(float %nB3)
  %mA01  = call float @llvm.maxnum.f32(float %aA0, float %aA1)
  %mA23  = call float @llvm.maxnum.f32(float %aA2, float %aA3)
  %mB01  = call float @llvm.maxnum.f32(float %aB0, float %aB1)
  %mB23  = call float @llvm.maxnum.f32(float %aB2, float %aB3)
  %mA    = call float @llvm.maxnum.f32(float %mA01, float %mA23)
  %mB    = call float @llvm.maxnum.f32(float %mB01, float %mB23)
  %mloc  = call float @llvm.maxnum.f32(float %mA, float %mB)
  %amax  = call float @w32_max(float %mloc)
  %sc    = fmul float %amax, 0x3F80204080000000
  %pos   = fcmp ogt float %amax, 0.0
  %inv0  = fdiv float 127.0, %amax
  %invq  = select i1 %pos, float %inv0, float 0.0

  %qfA0 = fmul float %nA0, %invq
  %qrA0 = call float @llvm.rint.f32(float %qfA0)
  %qcA0 = call float @llvm.minnum.f32(float %qrA0, float 127.0)
  %qdA0 = call float @llvm.maxnum.f32(float %qcA0, float -127.0)
  %qiA0 = fptosi float %qdA0 to i32
  %qfA1 = fmul float %nA1, %invq
  %qrA1 = call float @llvm.rint.f32(float %qfA1)
  %qcA1 = call float @llvm.minnum.f32(float %qrA1, float 127.0)
  %qdA1 = call float @llvm.maxnum.f32(float %qcA1, float -127.0)
  %qiA1 = fptosi float %qdA1 to i32
  %qfA2 = fmul float %nA2, %invq
  %qrA2 = call float @llvm.rint.f32(float %qfA2)
  %qcA2 = call float @llvm.minnum.f32(float %qrA2, float 127.0)
  %qdA2 = call float @llvm.maxnum.f32(float %qcA2, float -127.0)
  %qiA2 = fptosi float %qdA2 to i32
  %qfA3 = fmul float %nA3, %invq
  %qrA3 = call float @llvm.rint.f32(float %qfA3)
  %qcA3 = call float @llvm.minnum.f32(float %qrA3, float 127.0)
  %qdA3 = call float @llvm.maxnum.f32(float %qcA3, float -127.0)
  %qiA3 = fptosi float %qdA3 to i32

  %qfB0 = fmul float %nB0, %invq
  %qrB0 = call float @llvm.rint.f32(float %qfB0)
  %qcB0 = call float @llvm.minnum.f32(float %qrB0, float 127.0)
  %qdB0 = call float @llvm.maxnum.f32(float %qcB0, float -127.0)
  %qiB0 = fptosi float %qdB0 to i32
  %qfB1 = fmul float %nB1, %invq
  %qrB1 = call float @llvm.rint.f32(float %qfB1)
  %qcB1 = call float @llvm.minnum.f32(float %qrB1, float 127.0)
  %qdB1 = call float @llvm.maxnum.f32(float %qcB1, float -127.0)
  %qiB1 = fptosi float %qdB1 to i32
  %qfB2 = fmul float %nB2, %invq
  %qrB2 = call float @llvm.rint.f32(float %qfB2)
  %qcB2 = call float @llvm.minnum.f32(float %qrB2, float 127.0)
  %qdB2 = call float @llvm.maxnum.f32(float %qcB2, float -127.0)
  %qiB2 = fptosi float %qdB2 to i32
  %qfB3 = fmul float %nB3, %invq
  %qrB3 = call float @llvm.rint.f32(float %qfB3)
  %qcB3 = call float @llvm.minnum.f32(float %qrB3, float 127.0)
  %qdB3 = call float @llvm.maxnum.f32(float %qcB3, float -127.0)
  %qiB3 = fptosi float %qdB3 to i32

  %bA0m  = and i32 %qiA0, 255
  %bA1m  = and i32 %qiA1, 255
  %bA2m  = and i32 %qiA2, 255
  %bA3m  = and i32 %qiA3, 255
  %bA1s  = shl i32 %bA1m, 8
  %bA2s  = shl i32 %bA2m, 16
  %bA3s  = shl i32 %bA3m, 24
  %pA01  = or i32 %bA0m, %bA1s
  %pA23  = or i32 %bA2s, %bA3s
  %packA = or i32 %pA01, %pA23
  %xiA_o = call i64 @x16_i8_off(i32 %b, i32 %blk, i32 %nblk, i32 %l4)
  %pi8A  = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %xiA_o
  store i32 %packA, ptr addrspace(1) %pi8A, align 4

  %bB0m  = and i32 %qiB0, 255
  %bB1m  = and i32 %qiB1, 255
  %bB2m  = and i32 %qiB2, 255
  %bB3m  = and i32 %qiB3, 255
  %bB1s  = shl i32 %bB1m, 8
  %bB2s  = shl i32 %bB2m, 16
  %bB3s  = shl i32 %bB3m, 24
  %pB01  = or i32 %bB0m, %bB1s
  %pB23  = or i32 %bB2s, %bB3s
  %packB = or i32 %pB01, %pB23
  %xiB_o = call i64 @x16_i8_off(i32 %b, i32 %blk, i32 %nblk, i32 %l4B)
  %pi8B  = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %xiB_o
  store i32 %packB, ptr addrspace(1) %pi8B, align 4

  %sA0f = sitofp i32 %qiA0 to float
  %sA1f = sitofp i32 %qiA1 to float
  %sA2f = sitofp i32 %qiA2 to float
  %sA3f = sitofp i32 %qiA3 to float
  %vA0q = fmul float %sA0f, %sc
  %vA1q = fmul float %sA1f, %sc
  %vA2q = fmul float %sA2f, %sc
  %vA3q = fmul float %sA3f, %sc
  %a01q = fadd float %vA0q, %vA1q
  %a23q = fadd float %vA2q, %vA3q
  %a4q  = fadd float %a01q, %a23q
  %sumA = call float @w32_sum(float %a4q)

  %sB0f = sitofp i32 %qiB0 to float
  %sB1f = sitofp i32 %qiB1 to float
  %sB2f = sitofp i32 %qiB2 to float
  %sB3f = sitofp i32 %qiB3 to float
  %vB0q = fmul float %sB0f, %sc
  %vB1q = fmul float %sB1f, %sc
  %vB2q = fmul float %sB2f, %sc
  %vB3q = fmul float %sB3f, %sc
  %b01q = fadd float %vB0q, %vB1q
  %b23q = fadd float %vB2q, %vB3q
  %b4q  = fadd float %b01q, %b23q
  %sumB = call float @w32_sum(float %b4q)

  %btot = fadd float %sumA, %sumB
  br i1 %is0, label %st_blk, label %bnext

st_blk:
  %xs_o = call i64 @x16_sc_off(i32 %b, i32 %blk, i32 %nblk)
  %psc  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs_o
  store float %sc, ptr addrspace(1) %psc, align 4
  %psu  = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %xs_o
  store float %btot, ptr addrspace(1) %psu, align 4
  br label %bnext

bnext:
  %blk_n = add nuw i32 %blk, 8
  %more  = icmp ult i32 %blk_n, %nblk
  br i1 %more, label %bloop, label %exit

exit:
  ret void
}

; 5. glim_gemv_g256_b1_w32 — 1-Wave 16N-Tiled Coalesced 512B-Burst GEMV (4x more WGs/CU + 2x MLP)! Grid: ((N+15)/16)*32, WG: 32
define amdgpu_kernel void @glim_gemv_g256_b1_w32(
    ptr addrspace(1) noalias readonly %w_nib,
    ptr addrspace(1) noalias readonly %w_scmn,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %x_sum256,
    ptr addrspace(1) noalias writeonly %y,
    i32 %N, i32 %K) #1 {
entry:
  %lane  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %col   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4
  %nbase = shl i32 %gid, 4
  %ok    = icmp ult i32 %nbase, %N
  br i1 %ok, label %setup, label %exit

setup:
  %nblk   = lshr i32 %K, 8
  %nblk64 = zext i32 %nblk to i64
  %ntile  = lshr i32 %nbase, 4
  %nt64   = zext i32 %ntile to i64
  %nt_nb  = mul i64 %nt64, %nblk64
  %nt_b   = shl i64 %nt_nb, 11
  %lane64 = zext i32 %lane to i64
  %l16    = shl i64 %lane64, 4
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %w_nib, i64 %nt_b
  %w_lane = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %l16
  %nt_s   = shl i64 %nt_nb, 4
  %col64  = zext i32 %col to i64
  %s_base = getelementptr inbounds <2 x half>, ptr addrspace(1) %w_scmn, i64 %nt_s
  %s_col  = getelementptr inbounds <2 x half>, ptr addrspace(1) %s_base, i64 %col64
  %h256   = shl i32 %half, 8
  %h256_64 = zext i32 %h256 to i64
  %x_half = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %h256_64
  %row    = add i32 %nbase, %col
  %row64  = zext i32 %row to i64
  %is_h0  = icmp eq i32 %half, 0
  br label %blk_loop

blk_loop:
  %blk   = phi i32   [ 0, %setup ], [ %blk_n, %blk_done ]
  %acc   = phi float [ 0.0, %setup ], [ %acc_n, %blk_done ]
  %blk64 = zext i32 %blk to i64
  %boff  = shl i64 %blk64, 11
  %pw_b  = getelementptr inbounds i8, ptr addrspace(1) %w_lane, i64 %boff
  %kb0   = shl i64 %blk64, 12
  %px_b  = getelementptr inbounds i8, ptr addrspace(1) %x_half, i64 %kb0
  br label %g_loop

g_loop:
  %g     = phi i32 [ 0, %blk_loop ], [ %g_n, %g_loop ]
  %ia    = phi i32 [ 0, %blk_loop ], [ %d15, %g_loop ]
  %g64   = zext i32 %g to i64
  %g1024 = shl i64 %g64, 10
  %pw0   = getelementptr inbounds i8, ptr addrspace(1) %pw_b, i64 %g1024
  %pw1   = getelementptr inbounds i8, ptr addrspace(1) %pw0, i64 512
  %qs0   = load <4 x i32>, ptr addrspace(1) %pw0, align 16
  %qs1   = load <4 x i32>, ptr addrspace(1) %pw1, align 16

  %g2048 = shl i64 %g64, 11
  %pxl0  = getelementptr inbounds i8, ptr addrspace(1) %px_b, i64 %g2048
  %pxh0  = getelementptr inbounds i8, ptr addrspace(1) %pxl0, i64 512
  %pxl1  = getelementptr inbounds i8, ptr addrspace(1) %pxl0, i64 1024
  %pxh1  = getelementptr inbounds i8, ptr addrspace(1) %pxl0, i64 1536
  %xl0v  = load <4 x i32>, ptr addrspace(1) %pxl0, align 16
  %xh0v  = load <4 x i32>, ptr addrspace(1) %pxh0, align 16
  %xl1v  = load <4 x i32>, ptr addrspace(1) %pxl1, align 16
  %xh1v  = load <4 x i32>, ptr addrspace(1) %pxh1, align 16

  %wlo0 = and <4 x i32> %qs0, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %qsr0 = lshr <4 x i32> %qs0, <i32 4, i32 4, i32 4, i32 4>
  %whi0 = and <4 x i32> %qsr0, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %wlo1 = and <4 x i32> %qs1, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %qsr1 = lshr <4 x i32> %qs1, <i32 4, i32 4, i32 4, i32 4>
  %whi1 = and <4 x i32> %qsr1, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>

  %wl0 = extractelement <4 x i32> %wlo0, i32 0
  %wl1 = extractelement <4 x i32> %wlo0, i32 1
  %wl2 = extractelement <4 x i32> %wlo0, i32 2
  %wl3 = extractelement <4 x i32> %wlo0, i32 3
  %xl0 = extractelement <4 x i32> %xl0v, i32 0
  %xl1 = extractelement <4 x i32> %xl0v, i32 1
  %xl2 = extractelement <4 x i32> %xl0v, i32 2
  %xl3 = extractelement <4 x i32> %xl0v, i32 3
  %d0  = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wl0, i1 true, i32 %xl0, i32 %ia, i1 false)
  %d1  = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wl1, i1 true, i32 %xl1, i32 %d0, i1 false)
  %d2  = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wl2, i1 true, i32 %xl2, i32 %d1, i1 false)
  %d3  = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wl3, i1 true, i32 %xl3, i32 %d2, i1 false)

  %wh0 = extractelement <4 x i32> %whi0, i32 0
  %wh1 = extractelement <4 x i32> %whi0, i32 1
  %wh2 = extractelement <4 x i32> %whi0, i32 2
  %wh3 = extractelement <4 x i32> %whi0, i32 3
  %xh0 = extractelement <4 x i32> %xh0v, i32 0
  %xh1 = extractelement <4 x i32> %xh0v, i32 1
  %xh2 = extractelement <4 x i32> %xh0v, i32 2
  %xh3 = extractelement <4 x i32> %xh0v, i32 3
  %d4  = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wh0, i1 true, i32 %xh0, i32 %d3, i1 false)
  %d5  = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wh1, i1 true, i32 %xh1, i32 %d4, i1 false)
  %d6  = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wh2, i1 true, i32 %xh2, i32 %d5, i1 false)
  %d7  = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wh3, i1 true, i32 %xh3, i32 %d6, i1 false)

  %wl4 = extractelement <4 x i32> %wlo1, i32 0
  %wl5 = extractelement <4 x i32> %wlo1, i32 1
  %wl6 = extractelement <4 x i32> %wlo1, i32 2
  %wl7 = extractelement <4 x i32> %wlo1, i32 3
  %xl4 = extractelement <4 x i32> %xl1v, i32 0
  %xl5 = extractelement <4 x i32> %xl1v, i32 1
  %xl6 = extractelement <4 x i32> %xl1v, i32 2
  %xl7 = extractelement <4 x i32> %xl1v, i32 3
  %d8  = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wl4, i1 true, i32 %xl4, i32 %d7, i1 false)
  %d9  = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wl5, i1 true, i32 %xl5, i32 %d8, i1 false)
  %d10 = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wl6, i1 true, i32 %xl6, i32 %d9, i1 false)
  %d11 = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wl7, i1 true, i32 %xl7, i32 %d10, i1 false)

  %wh4 = extractelement <4 x i32> %whi1, i32 0
  %wh5 = extractelement <4 x i32> %whi1, i32 1
  %wh6 = extractelement <4 x i32> %whi1, i32 2
  %wh7 = extractelement <4 x i32> %whi1, i32 3
  %xh4 = extractelement <4 x i32> %xh1v, i32 0
  %xh5 = extractelement <4 x i32> %xh1v, i32 1
  %xh6 = extractelement <4 x i32> %xh1v, i32 2
  %xh7 = extractelement <4 x i32> %xh1v, i32 3
  %d12 = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wh4, i1 true, i32 %xh4, i32 %d11, i1 false)
  %d13 = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wh5, i1 true, i32 %xh5, i32 %d12, i1 false)
  %d14 = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wh6, i1 true, i32 %xh6, i32 %d13, i1 false)
  %d15 = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wh7, i1 true, i32 %xh7, i32 %d14, i1 false)

  %g_n = add i32 %g, 1
  %cg  = icmp ult i32 %g_n, 2
  br i1 %cg, label %g_loop, label %blk_done

blk_done:
  %part  = call i32 @llvm.amdgcn.permlanex16(i32 %d15, i32 %d15, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %dsum  = add i32 %d15, %part
  %dtf   = sitofp i32 %dsum to float
  %bs16  = shl i64 %blk64, 4
  %psl   = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %bs16
  %xsc   = load float, ptr addrspace(1) %psl, align 4
  %psm   = getelementptr inbounds <2 x half>, ptr addrspace(1) %s_col, i64 %bs16
  %smh   = load <2 x half>, ptr addrspace(1) %psm, align 4
  %sm    = fpext <2 x half> %smh to <2 x float>
  %sc    = extractelement <2 x float> %sm, i32 0
  %mn    = extractelement <2 x float> %sm, i32 1
  %sx    = fmul float %sc, %xsc
  %a1    = call float @llvm.fma.f32(float %sx, float %dtf, float %acc)
  %ps2   = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %bs16
  %xsum  = load float, ptr addrspace(1) %ps2, align 4
  %acc_n = call float @llvm.fma.f32(float %mn, float %xsum, float %a1)
  %blk_n = add i32 %blk, 1
  %more  = icmp ult i32 %blk_n, %nblk
  br i1 %more, label %blk_loop, label %reduce

reduce:
  br i1 %is_h0, label %store, label %exit

store:
  %py = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  store float %acc_n, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; (sdot4 removed — B>=2 routes directly to faster bit-exact wmma16!)
; 7. glim_gemm_g256_wmma16_w32 & glim_gemm_g256_wmma_w32 — Low-VGPR Single-Load ds_bpermute INT8 WMMA (FP16 scmn!)
define internal <8 x float> @wmma_acc8_bp(
    <8 x float> %acc, <8 x i32> %aq, float %sc, i32 %xs_bits, i32 %bp_base) alwaysinline {
  %b0 = add i32 %bp_base, 0
  %p0 = call i32 @llvm.amdgcn.ds.bpermute(i32 %b0, i32 %xs_bits)
  %x0 = bitcast i32 %p0 to float
  %q0 = extractelement <8 x i32> %aq, i32 0
  %f0 = sitofp i32 %q0 to float
  %s0 = fmul float %sc, %x0
  %o0 = extractelement <8 x float> %acc, i32 0
  %n0 = call float @llvm.fma.f32(float %s0, float %f0, float %o0)
  %v0 = insertelement <8 x float> %acc, float %n0, i32 0

  %b1 = add i32 %bp_base, 8
  %p1 = call i32 @llvm.amdgcn.ds.bpermute(i32 %b1, i32 %xs_bits)
  %x1 = bitcast i32 %p1 to float
  %q1 = extractelement <8 x i32> %aq, i32 1
  %f1 = sitofp i32 %q1 to float
  %s1 = fmul float %sc, %x1
  %o1 = extractelement <8 x float> %v0, i32 1
  %n1 = call float @llvm.fma.f32(float %s1, float %f1, float %o1)
  %v1 = insertelement <8 x float> %v0, float %n1, i32 1

  %b2 = add i32 %bp_base, 16
  %p2 = call i32 @llvm.amdgcn.ds.bpermute(i32 %b2, i32 %xs_bits)
  %x2 = bitcast i32 %p2 to float
  %q2 = extractelement <8 x i32> %aq, i32 2
  %f2 = sitofp i32 %q2 to float
  %s2 = fmul float %sc, %x2
  %o2 = extractelement <8 x float> %v1, i32 2
  %n2 = call float @llvm.fma.f32(float %s2, float %f2, float %o2)
  %v2 = insertelement <8 x float> %v1, float %n2, i32 2

  %b3 = add i32 %bp_base, 24
  %p3 = call i32 @llvm.amdgcn.ds.bpermute(i32 %b3, i32 %xs_bits)
  %x3 = bitcast i32 %p3 to float
  %q3 = extractelement <8 x i32> %aq, i32 3
  %f3 = sitofp i32 %q3 to float
  %s3 = fmul float %sc, %x3
  %o3 = extractelement <8 x float> %v2, i32 3
  %n3 = call float @llvm.fma.f32(float %s3, float %f3, float %o3)
  %v3 = insertelement <8 x float> %v2, float %n3, i32 3

  %b4 = add i32 %bp_base, 32
  %p4 = call i32 @llvm.amdgcn.ds.bpermute(i32 %b4, i32 %xs_bits)
  %x4 = bitcast i32 %p4 to float
  %q4 = extractelement <8 x i32> %aq, i32 4
  %f4 = sitofp i32 %q4 to float
  %s4 = fmul float %sc, %x4
  %o4 = extractelement <8 x float> %v3, i32 4
  %n4 = call float @llvm.fma.f32(float %s4, float %f4, float %o4)
  %v4 = insertelement <8 x float> %v3, float %n4, i32 4

  %b5 = add i32 %bp_base, 40
  %p5 = call i32 @llvm.amdgcn.ds.bpermute(i32 %b5, i32 %xs_bits)
  %x5 = bitcast i32 %p5 to float
  %q5 = extractelement <8 x i32> %aq, i32 5
  %f5 = sitofp i32 %q5 to float
  %s5 = fmul float %sc, %x5
  %o5 = extractelement <8 x float> %v4, i32 5
  %n5 = call float @llvm.fma.f32(float %s5, float %f5, float %o5)
  %v5 = insertelement <8 x float> %v4, float %n5, i32 5

  %b6 = add i32 %bp_base, 48
  %p6 = call i32 @llvm.amdgcn.ds.bpermute(i32 %b6, i32 %xs_bits)
  %x6 = bitcast i32 %p6 to float
  %q6 = extractelement <8 x i32> %aq, i32 6
  %f6 = sitofp i32 %q6 to float
  %s6 = fmul float %sc, %x6
  %o6 = extractelement <8 x float> %v5, i32 6
  %n6 = call float @llvm.fma.f32(float %s6, float %f6, float %o6)
  %v6 = insertelement <8 x float> %v5, float %n6, i32 6

  %b7 = add i32 %bp_base, 56
  %p7 = call i32 @llvm.amdgcn.ds.bpermute(i32 %b7, i32 %xs_bits)
  %x7 = bitcast i32 %p7 to float
  %q7 = extractelement <8 x i32> %aq, i32 7
  %f7 = sitofp i32 %q7 to float
  %s7 = fmul float %sc, %x7
  %o7 = extractelement <8 x float> %v6, i32 7
  %n7 = call float @llvm.fma.f32(float %s7, float %f7, float %o7)
  %v7 = insertelement <8 x float> %v6, float %n7, i32 7
  ret <8 x float> %v7
}

define internal <8 x float> @wmma_add_mn8_bp(
    <8 x float> %acc, float %mn, i32 %xu_bits, i32 %bp_base) alwaysinline {
  %b0 = add i32 %bp_base, 0
  %p0 = call i32 @llvm.amdgcn.ds.bpermute(i32 %b0, i32 %xu_bits)
  %u0 = bitcast i32 %p0 to float
  %o0 = extractelement <8 x float> %acc, i32 0
  %n0 = call float @llvm.fma.f32(float %mn, float %u0, float %o0)
  %v0 = insertelement <8 x float> %acc, float %n0, i32 0

  %b1 = add i32 %bp_base, 8
  %p1 = call i32 @llvm.amdgcn.ds.bpermute(i32 %b1, i32 %xu_bits)
  %u1 = bitcast i32 %p1 to float
  %o1 = extractelement <8 x float> %v0, i32 1
  %n1 = call float @llvm.fma.f32(float %mn, float %u1, float %o1)
  %v1 = insertelement <8 x float> %v0, float %n1, i32 1

  %b2 = add i32 %bp_base, 16
  %p2 = call i32 @llvm.amdgcn.ds.bpermute(i32 %b2, i32 %xu_bits)
  %u2 = bitcast i32 %p2 to float
  %o2 = extractelement <8 x float> %v1, i32 2
  %n2 = call float @llvm.fma.f32(float %mn, float %u2, float %o2)
  %v2 = insertelement <8 x float> %v1, float %n2, i32 2

  %b3 = add i32 %bp_base, 24
  %p3 = call i32 @llvm.amdgcn.ds.bpermute(i32 %b3, i32 %xu_bits)
  %u3 = bitcast i32 %p3 to float
  %o3 = extractelement <8 x float> %v2, i32 3
  %n3 = call float @llvm.fma.f32(float %mn, float %u3, float %o3)
  %v3 = insertelement <8 x float> %v2, float %n3, i32 3

  %b4 = add i32 %bp_base, 32
  %p4 = call i32 @llvm.amdgcn.ds.bpermute(i32 %b4, i32 %xu_bits)
  %u4 = bitcast i32 %p4 to float
  %o4 = extractelement <8 x float> %v3, i32 4
  %n4 = call float @llvm.fma.f32(float %mn, float %u4, float %o4)
  %v4 = insertelement <8 x float> %v3, float %n4, i32 4

  %b5 = add i32 %bp_base, 40
  %p5 = call i32 @llvm.amdgcn.ds.bpermute(i32 %b5, i32 %xu_bits)
  %u5 = bitcast i32 %p5 to float
  %o5 = extractelement <8 x float> %v4, i32 5
  %n5 = call float @llvm.fma.f32(float %mn, float %u5, float %o5)
  %v5 = insertelement <8 x float> %v4, float %n5, i32 5

  %b6 = add i32 %bp_base, 48
  %p6 = call i32 @llvm.amdgcn.ds.bpermute(i32 %b6, i32 %xu_bits)
  %u6 = bitcast i32 %p6 to float
  %o6 = extractelement <8 x float> %v5, i32 6
  %n6 = call float @llvm.fma.f32(float %mn, float %u6, float %o6)
  %v6 = insertelement <8 x float> %v5, float %n6, i32 6

  %b7 = add i32 %bp_base, 56
  %p7 = call i32 @llvm.amdgcn.ds.bpermute(i32 %b7, i32 %xu_bits)
  %u7 = bitcast i32 %p7 to float
  %o7 = extractelement <8 x float> %v6, i32 7
  %n7 = call float @llvm.fma.f32(float %mn, float %u7, float %o7)
  %v7 = insertelement <8 x float> %v6, float %n7, i32 7
  ret <8 x float> %v7
}

define internal void @wmma_st8(
    <8 x float> %acc, ptr addrspace(1) %y_f32, i64 %n64, i64 %N64, i32 %m_h, i32 %M) alwaysinline {
entry:
  %mr0 = add i32 %m_h, 0
  %ok0 = icmp ult i32 %mr0, %M
  br i1 %ok0, label %do0, label %nx0
do0:
  %m64_0 = zext i32 %mr0 to i64
  %yo0_0 = mul i64 %m64_0, %N64
  %yo_0 = add i64 %yo0_0, %n64
  %py_0 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo_0
  %fv_0 = extractelement <8 x float> %acc, i32 0
  store float %fv_0, ptr addrspace(1) %py_0, align 4
  br label %nx0
nx0:
  %mr1 = add i32 %m_h, 2
  %ok1 = icmp ult i32 %mr1, %M
  br i1 %ok1, label %do1, label %nx1
do1:
  %m64_1 = zext i32 %mr1 to i64
  %yo0_1 = mul i64 %m64_1, %N64
  %yo_1 = add i64 %yo0_1, %n64
  %py_1 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo_1
  %fv_1 = extractelement <8 x float> %acc, i32 1
  store float %fv_1, ptr addrspace(1) %py_1, align 4
  br label %nx1
nx1:
  %mr2 = add i32 %m_h, 4
  %ok2 = icmp ult i32 %mr2, %M
  br i1 %ok2, label %do2, label %nx2
do2:
  %m64_2 = zext i32 %mr2 to i64
  %yo0_2 = mul i64 %m64_2, %N64
  %yo_2 = add i64 %yo0_2, %n64
  %py_2 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo_2
  %fv_2 = extractelement <8 x float> %acc, i32 2
  store float %fv_2, ptr addrspace(1) %py_2, align 4
  br label %nx2
nx2:
  %mr3 = add i32 %m_h, 6
  %ok3 = icmp ult i32 %mr3, %M
  br i1 %ok3, label %do3, label %nx3
do3:
  %m64_3 = zext i32 %mr3 to i64
  %yo0_3 = mul i64 %m64_3, %N64
  %yo_3 = add i64 %yo0_3, %n64
  %py_3 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo_3
  %fv_3 = extractelement <8 x float> %acc, i32 3
  store float %fv_3, ptr addrspace(1) %py_3, align 4
  br label %nx3
nx3:
  %mr4 = add i32 %m_h, 8
  %ok4 = icmp ult i32 %mr4, %M
  br i1 %ok4, label %do4, label %nx4
do4:
  %m64_4 = zext i32 %mr4 to i64
  %yo0_4 = mul i64 %m64_4, %N64
  %yo_4 = add i64 %yo0_4, %n64
  %py_4 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo_4
  %fv_4 = extractelement <8 x float> %acc, i32 4
  store float %fv_4, ptr addrspace(1) %py_4, align 4
  br label %nx4
nx4:
  %mr5 = add i32 %m_h, 10
  %ok5 = icmp ult i32 %mr5, %M
  br i1 %ok5, label %do5, label %nx5
do5:
  %m64_5 = zext i32 %mr5 to i64
  %yo0_5 = mul i64 %m64_5, %N64
  %yo_5 = add i64 %yo0_5, %n64
  %py_5 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo_5
  %fv_5 = extractelement <8 x float> %acc, i32 5
  store float %fv_5, ptr addrspace(1) %py_5, align 4
  br label %nx5
nx5:
  %mr6 = add i32 %m_h, 12
  %ok6 = icmp ult i32 %mr6, %M
  br i1 %ok6, label %do6, label %nx6
do6:
  %m64_6 = zext i32 %mr6 to i64
  %yo0_6 = mul i64 %m64_6, %N64
  %yo_6 = add i64 %yo0_6, %n64
  %py_6 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo_6
  %fv_6 = extractelement <8 x float> %acc, i32 6
  store float %fv_6, ptr addrspace(1) %py_6, align 4
  br label %nx6
nx6:
  %mr7 = add i32 %m_h, 14
  %ok7 = icmp ult i32 %mr7, %M
  br i1 %ok7, label %do7, label %nx7
do7:
  %m64_7 = zext i32 %mr7 to i64
  %yo0_7 = mul i64 %m64_7, %N64
  %yo_7 = add i64 %yo0_7, %n64
  %py_7 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo_7
  %fv_7 = extractelement <8 x float> %acc, i32 7
  store float %fv_7, ptr addrspace(1) %py_7, align 4
  br label %nx7
nx7:
  ret void
}

define amdgpu_kernel void @glim_gemm_g256_wmma16_w32(
    ptr addrspace(1) noalias readonly %w_nib,
    ptr addrspace(1) noalias readonly %w_scmn,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %x_sum256,
    ptr addrspace(1) noalias writeonly %y_f32,
    i32 %N, i32 %K, i32 %M) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %col   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4

  %nwg64 = shl i32 %gid, 6
  %w16   = shl i32 %wave, 4
  %nbase = add i32 %nwg64, %w16
  %ok_n  = icmp ult i32 %nbase, %N
  br i1 %ok_n, label %setup, label %exit

setup:
  %nblk   = lshr i32 %K, 8
  %nblk64 = zext i32 %nblk to i64
  %nqb64  = zext i32 %nblk to i64
  %K64    = zext i32 %K to i64
  %hK64   = lshr i64 %K64, 1
  %N64    = zext i32 %N to i64

  %Nm1    = sub i32 %N, 1
  %n_raw  = add i32 %nbase, %col
  %n_ok   = icmp ult i32 %n_raw, %N
  %n_clmp = select i1 %n_ok, i32 %n_raw, i32 %Nm1
  %ntile  = lshr i32 %nbase, 4
  %nt64   = zext i32 %ntile to i64
  %col64  = zext i32 %col to i64
  %col16  = shl i64 %col64, 4
  %nt_nb  = mul i64 %nt64, %nblk64
  %nt_b   = shl i64 %nt_nb, 11
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %w_nib, i64 %nt_b
  %w_row  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %col16
  %nt_s   = shl i64 %nt_nb, 4
  %s_base = getelementptr inbounds <2 x half>, ptr addrspace(1) %w_scmn, i64 %nt_s
  %s_row  = getelementptr inbounds <2 x half>, ptr addrspace(1) %s_base, i64 %col64

  %Mm1    = sub i32 %M, 1
  %m0_lt  = icmp ult i32 %col, %M
  %m0_cl  = select i1 %m0_lt, i32 %col, i32 %Mm1
  %m0_c64 = zext i32 %m0_cl to i64
  %m0_16  = shl i64 %m0_c64, 4
  %x_row0 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %m0_16
  %xs_r0  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %m0_c64
  %xu_r0  = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %m0_c64
  %bp_b   = shl i32 %half, 2
  br label %blk_loop

blk_loop:
  %blk  = phi i32 [ 0, %setup ], [ %blk_n, %blk_done ]
  %acc0 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc0_m, %blk_done ]
  %cblk = icmp ult i32 %blk, %nblk
  br i1 %cblk, label %blk_body, label %store_out

blk_body:
  %blk64 = zext i32 %blk to i64
  %boff  = shl i64 %blk64, 11
  %pw    = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  %k_b0  = shl i64 %blk64, 12
  br label %g_loop

g_loop:
  %g     = phi i32 [ 0, %blk_body ], [ %g_n, %g_loop ]
  %ia0   = phi <8 x i32> [ zeroinitializer, %blk_body ], [ %aq_hi, %g_loop ]
  %g64   = zext i32 %g to i64
  %g512  = shl i64 %g64, 9
  %pqs0  = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 %g512
  %pqs1  = getelementptr inbounds i8, ptr addrspace(1) %pqs0, i64 256
  %qs0   = load <4 x i32>, ptr addrspace(1) %pqs0, align 16
  %qs1   = load <4 x i32>, ptr addrspace(1) %pqs1, align 16

  %wlo0  = and <4 x i32> %qs0, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %wlo1  = and <4 x i32> %qs1, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %g1024 = shl i64 %g64, 10
  %k_lo  = add i64 %k_b0, %g1024
  %px0a  = getelementptr inbounds i8, ptr addrspace(1) %x_row0, i64 %k_lo
  %px0b  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 256
  %xa0a  = load <4 x i32>, ptr addrspace(1) %px0a, align 16
  %xa0b  = load <4 x i32>, ptr addrspace(1) %px0b, align 16
  %aq_l0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0a, i1 false, <4 x i32> %wlo0, <8 x i32> %ia0, i1 false)
  %aq_lo = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0b, i1 false, <4 x i32> %wlo1, <8 x i32> %aq_l0, i1 false)

  %qs0h  = lshr <4 x i32> %qs0, <i32 4, i32 4, i32 4, i32 4>
  %qs1h  = lshr <4 x i32> %qs1, <i32 4, i32 4, i32 4, i32 4>
  %whi0  = and <4 x i32> %qs0h, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %whi1  = and <4 x i32> %qs1h, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %px0c  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 512
  %px0d  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 768
  %xa0c  = load <4 x i32>, ptr addrspace(1) %px0c, align 16
  %xa0d  = load <4 x i32>, ptr addrspace(1) %px0d, align 16
  %aq_h0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0c, i1 false, <4 x i32> %whi0, <8 x i32> %aq_lo, i1 false)
  %aq_hi = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0d, i1 false, <4 x i32> %whi1, <8 x i32> %aq_h0, i1 false)

  %g_n   = add i32 %g, 1
  %cg    = icmp ult i32 %g_n, 4
  br i1 %cg, label %g_loop, label %blk_done

blk_done:
  %bs16   = shl i64 %blk64, 4
  %psm    = getelementptr inbounds <2 x half>, ptr addrspace(1) %s_row, i64 %bs16
  %smh    = load <2 x half>, ptr addrspace(1) %psm, align 4
  %sm     = fpext <2 x half> %smh to <2 x float>
  %sc     = extractelement <2 x float> %sm, i32 0
  %mn     = extractelement <2 x float> %sm, i32 1
  %pxs    = getelementptr inbounds float, ptr addrspace(1) %xs_r0, i64 %bs16
  %xsf    = load float, ptr addrspace(1) %pxs, align 4
  %xsi    = bitcast float %xsf to i32
  %acc0_q = call <8 x float> @wmma_acc8_bp(<8 x float> %acc0, <8 x i32> %aq_hi, float %sc, i32 %xsi, i32 %bp_b)
  %pxu    = getelementptr inbounds float, ptr addrspace(1) %xu_r0, i64 %bs16
  %xuf    = load float, ptr addrspace(1) %pxu, align 4
  %xui    = bitcast float %xuf to i32
  %acc0_m = call <8 x float> @wmma_add_mn8_bp(<8 x float> %acc0_q, float %mn, i32 %xui, i32 %bp_b)
  %blk_n  = add i32 %blk, 1
  br label %blk_loop

store_out:
  br i1 %n_ok, label %do_store, label %exit

do_store:
  %nc64   = zext i32 %n_clmp to i64
  %half_s = lshr i32 %bp_b, 2
  call void @wmma_st8(<8 x float> %acc0, ptr addrspace(1) %y_f32, i64 %nc64, i64 %N64, i32 %half_s, i32 %M)
  br label %exit

exit:
  ret void
}

define amdgpu_kernel void @glim_gemm_g256_wmma_w32(
    ptr addrspace(1) noalias readonly %w_nib,
    ptr addrspace(1) noalias readonly %w_scmn,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %x_sum256,
    ptr addrspace(1) noalias writeonly %y_f32,
    i32 %N, i32 %K, i32 %M) #4 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %col   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4

  %Nt64  = add i32 %N, 63
  %n_wgx = lshr i32 %Nt64, 6
  %mtile = udiv i32 %gid, %n_wgx
  %n_wg  = urem i32 %gid, %n_wgx
  %mbase = shl i32 %mtile, 5
  %nwg64 = shl i32 %n_wg, 6
  %w16   = shl i32 %wave, 4
  %nbase = add i32 %nwg64, %w16
  %ok_n  = icmp ult i32 %nbase, %N
  br i1 %ok_n, label %setup, label %exit

setup:
  %nblk   = lshr i32 %K, 8
  %nblk64 = zext i32 %nblk to i64
  %nqb64  = zext i32 %nblk to i64
  %K64    = zext i32 %K to i64
  %hK64   = lshr i64 %K64, 1
  %N64    = zext i32 %N to i64

  %Nm1    = sub i32 %N, 1
  %n_raw  = add i32 %nbase, %col
  %n_ok   = icmp ult i32 %n_raw, %N
  %n_clmp = select i1 %n_ok, i32 %n_raw, i32 %Nm1
  %ntile  = lshr i32 %nbase, 4
  %nt64   = zext i32 %ntile to i64
  %col64  = zext i32 %col to i64
  %col16  = shl i64 %col64, 4
  %nt_nb  = mul i64 %nt64, %nblk64
  %nt_b   = shl i64 %nt_nb, 11
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %w_nib, i64 %nt_b
  %w_row  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %col16
  %nt_s   = shl i64 %nt_nb, 4
  %s_base = getelementptr inbounds <2 x half>, ptr addrspace(1) %w_scmn, i64 %nt_s
  %s_row  = getelementptr inbounds <2 x half>, ptr addrspace(1) %s_base, i64 %col64

  %Mm1    = sub i32 %M, 1
  %m0_raw = add i32 %mbase, %col
  %m0_lt  = icmp ult i32 %m0_raw, %M
  %m0_cl  = select i1 %m0_lt, i32 %m0_raw, i32 %Mm1
  %m0_tb  = lshr i32 %m0_cl, 4
  %m0_ml  = and i32 %m0_cl, 15
  %m0_t64 = zext i32 %m0_tb to i64
  %m0_l64 = zext i32 %m0_ml to i64
  %m0_tnb = mul i64 %m0_t64, %nblk64
  %m0_x0  = shl i64 %m0_tnb, 12
  %m0_l16 = shl i64 %m0_l64, 4
  %x0_off = add i64 %m0_x0, %m0_l16
  %x_row0 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x0_off
  %m0_s0  = shl i64 %m0_tnb, 4
  %xs0_o  = add i64 %m0_s0, %m0_l64
  %xs_r0  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs0_o
  %xu_r0  = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %xs0_o

  %m_hi   = add i32 %mbase, 16
  %m1_raw = add i32 %m_hi, %col
  %m1_lt  = icmp ult i32 %m1_raw, %M
  %m1_cl  = select i1 %m1_lt, i32 %m1_raw, i32 %Mm1
  %m1_tb  = lshr i32 %m1_cl, 4
  %m1_ml  = and i32 %m1_cl, 15
  %m1_t64 = zext i32 %m1_tb to i64
  %m1_l64 = zext i32 %m1_ml to i64
  %m1_tnb = mul i64 %m1_t64, %nblk64
  %m1_x0  = shl i64 %m1_tnb, 12
  %m1_l16 = shl i64 %m1_l64, 4
  %x1_off = add i64 %m1_x0, %m1_l16
  %x_row1 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x1_off
  %m1_s0  = shl i64 %m1_tnb, 4
  %xs1_o  = add i64 %m1_s0, %m1_l64
  %xs_r1  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs1_o
  %xu_r1  = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %xs1_o

  %m0_h   = add i32 %mbase, %half
  %m1_h   = add i32 %m_hi, %half
  %bp_b   = shl i32 %half, 2
  br label %blk_loop

blk_loop:
  %blk  = phi i32 [ 0, %setup ], [ %blk_n, %blk_done ]
  %acc0 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc0_m, %blk_done ]
  %acc1 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc1_m, %blk_done ]
  %cblk = icmp ult i32 %blk, %nblk
  br i1 %cblk, label %blk_body, label %store_out

blk_body:
  %blk64 = zext i32 %blk to i64
  %boff  = shl i64 %blk64, 11
  %pw    = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  %k_b0  = shl i64 %blk64, 12
  br label %g_loop

g_loop:
  %g     = phi i32 [ 0, %blk_body ], [ %g_n, %g_loop ]
  %ia0   = phi <8 x i32> [ zeroinitializer, %blk_body ], [ %aq0hi, %g_loop ]
  %ia1   = phi <8 x i32> [ zeroinitializer, %blk_body ], [ %aq1hi, %g_loop ]
  %g64   = zext i32 %g to i64
  %g512  = shl i64 %g64, 9
  %pqs0  = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 %g512
  %pqs1  = getelementptr inbounds i8, ptr addrspace(1) %pqs0, i64 256
  %qs0   = load <4 x i32>, ptr addrspace(1) %pqs0, align 16
  %qs1   = load <4 x i32>, ptr addrspace(1) %pqs1, align 16

  %wlo0  = and <4 x i32> %qs0, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %wlo1  = and <4 x i32> %qs1, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %g1024 = shl i64 %g64, 10
  %k_lo  = add i64 %k_b0, %g1024

  %px0a  = getelementptr inbounds i8, ptr addrspace(1) %x_row0, i64 %k_lo
  %px0b  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 256
  %xa0a  = load <4 x i32>, ptr addrspace(1) %px0a, align 16
  %xa0b  = load <4 x i32>, ptr addrspace(1) %px0b, align 16
  %aq0l0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0a, i1 false, <4 x i32> %wlo0, <8 x i32> %ia0, i1 false)
  %aq0lo = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0b, i1 false, <4 x i32> %wlo1, <8 x i32> %aq0l0, i1 false)

  %px1a  = getelementptr inbounds i8, ptr addrspace(1) %x_row1, i64 %k_lo
  %px1b  = getelementptr inbounds i8, ptr addrspace(1) %px1a, i64 256
  %xa1a  = load <4 x i32>, ptr addrspace(1) %px1a, align 16
  %xa1b  = load <4 x i32>, ptr addrspace(1) %px1b, align 16
  %aq1l0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1a, i1 false, <4 x i32> %wlo0, <8 x i32> %ia1, i1 false)
  %aq1lo = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1b, i1 false, <4 x i32> %wlo1, <8 x i32> %aq1l0, i1 false)

  %qs0h  = lshr <4 x i32> %qs0, <i32 4, i32 4, i32 4, i32 4>
  %qs1h  = lshr <4 x i32> %qs1, <i32 4, i32 4, i32 4, i32 4>
  %whi0  = and <4 x i32> %qs0h, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %whi1  = and <4 x i32> %qs1h, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>

  %px0c  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 512
  %px0d  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 768
  %xa0c  = load <4 x i32>, ptr addrspace(1) %px0c, align 16
  %xa0d  = load <4 x i32>, ptr addrspace(1) %px0d, align 16
  %aq0h0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0c, i1 false, <4 x i32> %whi0, <8 x i32> %aq0lo, i1 false)
  %aq0hi = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0d, i1 false, <4 x i32> %whi1, <8 x i32> %aq0h0, i1 false)

  %px1c  = getelementptr inbounds i8, ptr addrspace(1) %px1a, i64 512
  %px1d  = getelementptr inbounds i8, ptr addrspace(1) %px1a, i64 768
  %xa1c  = load <4 x i32>, ptr addrspace(1) %px1c, align 16
  %xa1d  = load <4 x i32>, ptr addrspace(1) %px1d, align 16
  %aq1h0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1c, i1 false, <4 x i32> %whi0, <8 x i32> %aq1lo, i1 false)
  %aq1hi = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1d, i1 false, <4 x i32> %whi1, <8 x i32> %aq1h0, i1 false)

  %g_n   = add i32 %g, 1
  %cg    = icmp ult i32 %g_n, 4
  br i1 %cg, label %g_loop, label %blk_done

blk_done:
  %bs16   = shl i64 %blk64, 4
  %psm    = getelementptr inbounds <2 x half>, ptr addrspace(1) %s_row, i64 %bs16
  %smh    = load <2 x half>, ptr addrspace(1) %psm, align 4
  %sm     = fpext <2 x half> %smh to <2 x float>
  %sc     = extractelement <2 x float> %sm, i32 0
  %mn     = extractelement <2 x float> %sm, i32 1
  %pxs0   = getelementptr inbounds float, ptr addrspace(1) %xs_r0, i64 %bs16
  %xs0f   = load float, ptr addrspace(1) %pxs0, align 4
  %xs0i   = bitcast float %xs0f to i32
  %acc0_q = call <8 x float> @wmma_acc8_bp(<8 x float> %acc0, <8 x i32> %aq0hi, float %sc, i32 %xs0i, i32 %bp_b)
  %pxu0   = getelementptr inbounds float, ptr addrspace(1) %xu_r0, i64 %bs16
  %xu0f   = load float, ptr addrspace(1) %pxu0, align 4
  %xu0i   = bitcast float %xu0f to i32
  %acc0_m = call <8 x float> @wmma_add_mn8_bp(<8 x float> %acc0_q, float %mn, i32 %xu0i, i32 %bp_b)
  %pxs1   = getelementptr inbounds float, ptr addrspace(1) %xs_r1, i64 %bs16
  %xs1f   = load float, ptr addrspace(1) %pxs1, align 4
  %xs1i   = bitcast float %xs1f to i32
  %acc1_q = call <8 x float> @wmma_acc8_bp(<8 x float> %acc1, <8 x i32> %aq1hi, float %sc, i32 %xs1i, i32 %bp_b)
  %pxu1   = getelementptr inbounds float, ptr addrspace(1) %xu_r1, i64 %bs16
  %xu1f   = load float, ptr addrspace(1) %pxu1, align 4
  %xu1i   = bitcast float %xu1f to i32
  %acc1_m = call <8 x float> @wmma_add_mn8_bp(<8 x float> %acc1_q, float %mn, i32 %xu1i, i32 %bp_b)
  %blk_n  = add i32 %blk, 1
  br label %blk_loop

store_out:
  br i1 %n_ok, label %do_store, label %exit

do_store:
  %nc64   = zext i32 %n_clmp to i64
  call void @wmma_st8(<8 x float> %acc0, ptr addrspace(1) %y_f32, i64 %nc64, i64 %N64, i32 %m0_h, i32 %M)
  call void @wmma_st8(<8 x float> %acc1, ptr addrspace(1) %y_f32, i64 %nc64, i64 %N64, i32 %m1_h, i32 %M)
  br label %exit

exit:
  ret void
}

; 7b. glim_gemm_g256_wmma64_w32 — Single-Weight-Read 64Mx64N INT8 WMMA (2x fewer DRAM reads for B=48..512!)
define amdgpu_kernel void @glim_gemm_g256_wmma64_w32(
    ptr addrspace(1) noalias readonly %w_nib,
    ptr addrspace(1) noalias readonly %w_scmn,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %x_sum256,
    ptr addrspace(1) noalias writeonly %y_f32,
    i32 %N, i32 %K, i32 %M) #5 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %col   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4

  %Nt64  = add i32 %N, 63
  %n_wgx = lshr i32 %Nt64, 6
  %mtile = udiv i32 %gid, %n_wgx
  %n_wg  = urem i32 %gid, %n_wgx
  %mbase = shl i32 %mtile, 6
  %nwg64 = shl i32 %n_wg, 6
  %w16   = shl i32 %wave, 4
  %nbase = add i32 %nwg64, %w16
  %ok_n  = icmp ult i32 %nbase, %N
  br i1 %ok_n, label %setup, label %exit

setup:
  %nblk   = lshr i32 %K, 8
  %nblk64 = zext i32 %nblk to i64
  %K64    = zext i32 %K to i64
  %hK64   = lshr i64 %K64, 1
  %N64    = zext i32 %N to i64
  %K16    = shl i64 %K64, 4
  %K32    = shl i64 %K64, 5
  %K48    = add i64 %K32, %K16
  %nb16   = shl i64 %nblk64, 4
  %nb32   = shl i64 %nblk64, 5
  %nb48   = add i64 %nb32, %nb16

  %Nm1    = sub i32 %N, 1
  %n_raw  = add i32 %nbase, %col
  %n_ok   = icmp ult i32 %n_raw, %N
  %n_clmp = select i1 %n_ok, i32 %n_raw, i32 %Nm1
  %ntile  = lshr i32 %nbase, 4
  %nt64   = zext i32 %ntile to i64
  %col64  = zext i32 %col to i64
  %col16  = shl i64 %col64, 4
  %nt_nb  = mul i64 %nt64, %nblk64
  %nt_b   = shl i64 %nt_nb, 11
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %w_nib, i64 %nt_b
  %w_row  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %col16
  %nt_s   = shl i64 %nt_nb, 4
  %s_base = getelementptr inbounds <2 x half>, ptr addrspace(1) %w_scmn, i64 %nt_s
  %s_row  = getelementptr inbounds <2 x half>, ptr addrspace(1) %s_base, i64 %col64

  ; 16M-tiled x_i8/x_sc/x_sum256: mbase is multiple of 64, so tile 0..3 stride is EXACTLY K16 / nb16!
  %mb64   = zext i32 %mbase to i64
  %mb_x0  = mul i64 %mb64, %K64
  %x0_off = add i64 %mb_x0, %col16
  %x_row0 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x0_off
  %mb_s0  = mul i64 %mb64, %nblk64
  %xs0_o  = add i64 %mb_s0, %col64
  %xs_r0  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs0_o
  %xu_r0  = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %xs0_o
  %bp_b   = shl i32 %half, 2
  br label %blk_loop

blk_loop:
  %blk  = phi i32 [ 0, %setup ], [ %blk_n, %blk_done ]
  %acc0 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc0_m, %blk_done ]
  %acc1 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc1_m, %blk_done ]
  %acc2 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc2_m, %blk_done ]
  %acc3 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc3_m, %blk_done ]
  %cblk = icmp ult i32 %blk, %nblk
  br i1 %cblk, label %blk_body, label %store_out

blk_body:
  %blk64 = zext i32 %blk to i64
  %boff  = shl i64 %blk64, 11
  %pw    = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  %k_b0  = shl i64 %blk64, 12
  br label %g_loop

g_loop:
  %g     = phi i32 [ 0, %blk_body ], [ %g_n, %g_loop ]
  %ia0   = phi <8 x i32> [ zeroinitializer, %blk_body ], [ %aq0hi, %g_loop ]
  %ia1   = phi <8 x i32> [ zeroinitializer, %blk_body ], [ %aq1hi, %g_loop ]
  %ia2   = phi <8 x i32> [ zeroinitializer, %blk_body ], [ %aq2hi, %g_loop ]
  %ia3   = phi <8 x i32> [ zeroinitializer, %blk_body ], [ %aq3hi, %g_loop ]
  %g64   = zext i32 %g to i64
  %g512  = shl i64 %g64, 9
  %pqs0  = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 %g512
  %pqs1  = getelementptr inbounds i8, ptr addrspace(1) %pqs0, i64 256
  %qs0   = load <4 x i32>, ptr addrspace(1) %pqs0, align 16
  %qs1   = load <4 x i32>, ptr addrspace(1) %pqs1, align 16

  %wlo0  = and <4 x i32> %qs0, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %wlo1  = and <4 x i32> %qs1, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %g1024 = shl i64 %g64, 10
  %k_lo  = add i64 %k_b0, %g1024
  %px0a  = getelementptr inbounds i8, ptr addrspace(1) %x_row0, i64 %k_lo
  %px0b  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 256
  %xa0a  = load <4 x i32>, ptr addrspace(1) %px0a, align 16
  %xa0b  = load <4 x i32>, ptr addrspace(1) %px0b, align 16
  %aq0l0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0a, i1 false, <4 x i32> %wlo0, <8 x i32> %ia0, i1 false)
  %aq0lo = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0b, i1 false, <4 x i32> %wlo1, <8 x i32> %aq0l0, i1 false)

  %px1a  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 %K16
  %px1b  = getelementptr inbounds i8, ptr addrspace(1) %px1a, i64 256
  %xa1a  = load <4 x i32>, ptr addrspace(1) %px1a, align 16
  %xa1b  = load <4 x i32>, ptr addrspace(1) %px1b, align 16
  %aq1l0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1a, i1 false, <4 x i32> %wlo0, <8 x i32> %ia1, i1 false)
  %aq1lo = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1b, i1 false, <4 x i32> %wlo1, <8 x i32> %aq1l0, i1 false)

  %px2a  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 %K32
  %px2b  = getelementptr inbounds i8, ptr addrspace(1) %px2a, i64 256
  %xa2a  = load <4 x i32>, ptr addrspace(1) %px2a, align 16
  %xa2b  = load <4 x i32>, ptr addrspace(1) %px2b, align 16
  %aq2l0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa2a, i1 false, <4 x i32> %wlo0, <8 x i32> %ia2, i1 false)
  %aq2lo = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa2b, i1 false, <4 x i32> %wlo1, <8 x i32> %aq2l0, i1 false)

  %px3a  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 %K48
  %px3b  = getelementptr inbounds i8, ptr addrspace(1) %px3a, i64 256
  %xa3a  = load <4 x i32>, ptr addrspace(1) %px3a, align 16
  %xa3b  = load <4 x i32>, ptr addrspace(1) %px3b, align 16
  %aq3l0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa3a, i1 false, <4 x i32> %wlo0, <8 x i32> %ia3, i1 false)
  %aq3lo = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa3b, i1 false, <4 x i32> %wlo1, <8 x i32> %aq3l0, i1 false)

  %qs0h  = lshr <4 x i32> %qs0, <i32 4, i32 4, i32 4, i32 4>
  %qs1h  = lshr <4 x i32> %qs1, <i32 4, i32 4, i32 4, i32 4>
  %whi0  = and <4 x i32> %qs0h, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %whi1  = and <4 x i32> %qs1h, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>

  %px0c  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 512
  %px0d  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 768
  %xa0c  = load <4 x i32>, ptr addrspace(1) %px0c, align 16
  %xa0d  = load <4 x i32>, ptr addrspace(1) %px0d, align 16
  %aq0h0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0c, i1 false, <4 x i32> %whi0, <8 x i32> %aq0lo, i1 false)
  %aq0hi = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0d, i1 false, <4 x i32> %whi1, <8 x i32> %aq0h0, i1 false)

  %px1c  = getelementptr inbounds i8, ptr addrspace(1) %px1a, i64 512
  %px1d  = getelementptr inbounds i8, ptr addrspace(1) %px1a, i64 768
  %xa1c  = load <4 x i32>, ptr addrspace(1) %px1c, align 16
  %xa1d  = load <4 x i32>, ptr addrspace(1) %px1d, align 16
  %aq1h0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1c, i1 false, <4 x i32> %whi0, <8 x i32> %aq1lo, i1 false)
  %aq1hi = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1d, i1 false, <4 x i32> %whi1, <8 x i32> %aq1h0, i1 false)

  %px2c  = getelementptr inbounds i8, ptr addrspace(1) %px2a, i64 512
  %px2d  = getelementptr inbounds i8, ptr addrspace(1) %px2a, i64 768
  %xa2c  = load <4 x i32>, ptr addrspace(1) %px2c, align 16
  %xa2d  = load <4 x i32>, ptr addrspace(1) %px2d, align 16
  %aq2h0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa2c, i1 false, <4 x i32> %whi0, <8 x i32> %aq2lo, i1 false)
  %aq2hi = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa2d, i1 false, <4 x i32> %whi1, <8 x i32> %aq2h0, i1 false)

  %px3c  = getelementptr inbounds i8, ptr addrspace(1) %px3a, i64 512
  %px3d  = getelementptr inbounds i8, ptr addrspace(1) %px3a, i64 768
  %xa3c  = load <4 x i32>, ptr addrspace(1) %px3c, align 16
  %xa3d  = load <4 x i32>, ptr addrspace(1) %px3d, align 16
  %aq3h0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa3c, i1 false, <4 x i32> %whi0, <8 x i32> %aq3lo, i1 false)
  %aq3hi = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa3d, i1 false, <4 x i32> %whi1, <8 x i32> %aq3h0, i1 false)

  %g_n   = add i32 %g, 1
  %cg    = icmp ult i32 %g_n, 4
  br i1 %cg, label %g_loop, label %blk_done

blk_done:
  %bs16   = shl i64 %blk64, 4
  %psm    = getelementptr inbounds <2 x half>, ptr addrspace(1) %s_row, i64 %bs16
  %smh    = load <2 x half>, ptr addrspace(1) %psm, align 4
  %sm     = fpext <2 x half> %smh to <2 x float>
  %sc     = extractelement <2 x float> %sm, i32 0
  %mn     = extractelement <2 x float> %sm, i32 1

  %pxs0   = getelementptr inbounds float, ptr addrspace(1) %xs_r0, i64 %bs16
  %xs0f   = load float, ptr addrspace(1) %pxs0, align 4
  %xs0i   = bitcast float %xs0f to i32
  %acc0_q = call <8 x float> @wmma_acc8_bp(<8 x float> %acc0, <8 x i32> %aq0hi, float %sc, i32 %xs0i, i32 %bp_b)
  %pxu0   = getelementptr inbounds float, ptr addrspace(1) %xu_r0, i64 %bs16
  %xu0f   = load float, ptr addrspace(1) %pxu0, align 4
  %xu0i   = bitcast float %xu0f to i32
  %acc0_m = call <8 x float> @wmma_add_mn8_bp(<8 x float> %acc0_q, float %mn, i32 %xu0i, i32 %bp_b)

  %pxs1   = getelementptr inbounds float, ptr addrspace(1) %pxs0, i64 %nb16
  %xs1f   = load float, ptr addrspace(1) %pxs1, align 4
  %xs1i   = bitcast float %xs1f to i32
  %acc1_q = call <8 x float> @wmma_acc8_bp(<8 x float> %acc1, <8 x i32> %aq1hi, float %sc, i32 %xs1i, i32 %bp_b)
  %pxu1   = getelementptr inbounds float, ptr addrspace(1) %pxu0, i64 %nb16
  %xu1f   = load float, ptr addrspace(1) %pxu1, align 4
  %xu1i   = bitcast float %xu1f to i32
  %acc1_m = call <8 x float> @wmma_add_mn8_bp(<8 x float> %acc1_q, float %mn, i32 %xu1i, i32 %bp_b)

  %pxs2   = getelementptr inbounds float, ptr addrspace(1) %pxs0, i64 %nb32
  %xs2f   = load float, ptr addrspace(1) %pxs2, align 4
  %xs2i   = bitcast float %xs2f to i32
  %acc2_q = call <8 x float> @wmma_acc8_bp(<8 x float> %acc2, <8 x i32> %aq2hi, float %sc, i32 %xs2i, i32 %bp_b)
  %pxu2   = getelementptr inbounds float, ptr addrspace(1) %pxu0, i64 %nb32
  %xu2f   = load float, ptr addrspace(1) %pxu2, align 4
  %xu2i   = bitcast float %xu2f to i32
  %acc2_m = call <8 x float> @wmma_add_mn8_bp(<8 x float> %acc2_q, float %mn, i32 %xu2i, i32 %bp_b)

  %pxs3   = getelementptr inbounds float, ptr addrspace(1) %pxs0, i64 %nb48
  %xs3f   = load float, ptr addrspace(1) %pxs3, align 4
  %xs3i   = bitcast float %xs3f to i32
  %acc3_q = call <8 x float> @wmma_acc8_bp(<8 x float> %acc3, <8 x i32> %aq3hi, float %sc, i32 %xs3i, i32 %bp_b)
  %pxu3   = getelementptr inbounds float, ptr addrspace(1) %pxu0, i64 %nb48
  %xu3f   = load float, ptr addrspace(1) %pxu3, align 4
  %xu3i   = bitcast float %xu3f to i32
  %acc3_m = call <8 x float> @wmma_add_mn8_bp(<8 x float> %acc3_q, float %mn, i32 %xu3i, i32 %bp_b)

  %blk_n  = add i32 %blk, 1
  br label %blk_loop

store_out:
  br i1 %n_ok, label %do_store, label %exit

do_store:
  %nc64   = zext i32 %n_clmp to i64
  %half_s = lshr i32 %bp_b, 2
  %m0_h   = add i32 %mbase, %half_s
  %m1_h   = add i32 %m0_h, 16
  %m2_h   = add i32 %m0_h, 32
  %m3_h   = add i32 %m0_h, 48
  call void @wmma_st8(<8 x float> %acc0, ptr addrspace(1) %y_f32, i64 %nc64, i64 %N64, i32 %m0_h, i32 %M)
  call void @wmma_st8(<8 x float> %acc1, ptr addrspace(1) %y_f32, i64 %nc64, i64 %N64, i32 %m1_h, i32 %M)
  call void @wmma_st8(<8 x float> %acc2, ptr addrspace(1) %y_f32, i64 %nc64, i64 %N64, i32 %m2_h, i32 %M)
  call void @wmma_st8(<8 x float> %acc3, ptr addrspace(1) %y_f32, i64 %nc64, i64 %N64, i32 %m3_h, i32 %M)
  br label %exit

exit:
  ret void
}

; 8. glim_qk_norm_rope_kv_w32 (supports fused strided QKV+Gate buffer + optional DDTree depth!)
define amdgpu_kernel void @glim_qk_norm_rope_kv_w32(
    ptr addrspace(1) %q_buf,
    ptr addrspace(1) %k_buf,
    ptr addrspace(1) noalias readonly %v_buf,
    ptr addrspace(1) noalias readonly %q_norm,
    ptr addrspace(1) noalias readonly %k_norm,
    ptr addrspace(1) %kv_k,
    ptr addrspace(1) %kv_v,
    ptr addrspace(1) noalias readonly %tree_depth,
    i32 %pos0, i32 %B, i32 %n_q, i32 %n_kv, i32 %is_swa, i32 %kv_cap, i32 %row_stride) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %ntot = add i32 %n_q, %n_kv
  %b    = udiv i32 %gid, %ntot
  %h    = urem i32 %gid, %ntot
  %ok   = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %exit

work:
  %is_q  = icmp ult i32 %h, %n_q
  %kh    = sub i32 %h, %n_q
  %is_tr = icmp ne ptr addrspace(1) %tree_depth, null
  br i1 %is_tr, label %ld_td, label %no_td

ld_td:
  %b64t  = zext i32 %b to i64
  %ptd   = getelementptr inbounds i32, ptr addrspace(1) %tree_depth, i64 %b64t
  %tdep  = load i32, ptr addrspace(1) %ptd, align 4
  br label %got_pos

no_td:
  br label %got_pos

got_pos:
  %rel_p = phi i32 [ %tdep, %ld_td ], [ %b, %no_td ]
  %pos   = add i32 %pos0, %rel_p
  %posf  = uitofp i32 %pos to float

  %is_neox = icmp eq i32 %is_swa, 2
  %l2_32   = shl i32 %lane, 1
  %l2p1    = or i32 %l2_32, 1
  %l2p64   = add i32 %l2_32, 64
  %l2p65   = or i32 %l2p64, 1
  %ln32    = add i32 %lane, 32
  %ln64    = add i32 %lane, 64
  %ln96    = add i32 %lane, 96
  %j0      = select i1 %is_neox, i32 %lane, i32 %l2_32
  %j1      = select i1 %is_neox, i32 %ln64, i32 %l2p1
  %j2      = select i1 %is_neox, i32 %ln32, i32 %l2p64
  %j3      = select i1 %is_neox, i32 %ln96, i32 %l2p65
  %i0      = zext i32 %j0 to i64
  %i1      = zext i32 %j1 to i64
  %i2      = zext i32 %j2 to i64
  %i3      = zext i32 %j3 to i64

  %b64   = zext i32 %b to i64
  %nq64  = zext i32 %n_q to i64
  %nkv64 = zext i32 %n_kv to i64
  %h64   = zext i32 %h to i64
  %kh64  = zext i32 %kh to i64
  %has_s = icmp ne i32 %row_stride, 0
  %rs64  = zext i32 %row_stride to i64
  %q_st0 = shl i64 %nq64, 7
  %k_st0 = shl i64 %nkv64, 7
  %q_st  = select i1 %has_s, i64 %rs64, i64 %q_st0
  %k_st  = select i1 %has_s, i64 %rs64, i64 %k_st0

  %q_rb  = mul i64 %b64, %q_st
  %q_ho  = shl i64 %h64, 7
  %q_off = add i64 %q_rb, %q_ho
  %k_rb  = mul i64 %b64, %k_st
  %k_ho  = shl i64 %kh64, 7
  %k_off = add i64 %k_rb, %k_ho

  %pq_h  = getelementptr inbounds float, ptr addrspace(1) %q_buf, i64 %q_off
  %pk_h  = getelementptr inbounds float, ptr addrspace(1) %k_buf, i64 %k_off
  %ptr_x = select i1 %is_q, ptr addrspace(1) %pq_h, ptr addrspace(1) %pk_h
  %ptr_w = select i1 %is_q, ptr addrspace(1) %q_norm, ptr addrspace(1) %k_norm

  %px0 = getelementptr inbounds float, ptr addrspace(1) %ptr_x, i64 %i0
  %px1 = getelementptr inbounds float, ptr addrspace(1) %ptr_x, i64 %i1
  %px2 = getelementptr inbounds float, ptr addrspace(1) %ptr_x, i64 %i2
  %px3 = getelementptr inbounds float, ptr addrspace(1) %ptr_x, i64 %i3
  %x0  = load float, ptr addrspace(1) %px0, align 4
  %x1  = load float, ptr addrspace(1) %px1, align 4
  %x2  = load float, ptr addrspace(1) %px2, align 4
  %x3  = load float, ptr addrspace(1) %px3, align 4

  %s0  = fmul float %x0, %x0
  %s1  = call float @llvm.fma.f32(float %x1, float %x1, float %s0)
  %s2  = call float @llvm.fma.f32(float %x2, float %x2, float %s1)
  %s3  = call float @llvm.fma.f32(float %x3, float %x3, float %s2)
  %tot = call float @w32_sum(float %s3)
  %ms  = fmul float %tot, 0x3F80000000000000
  %mse = fadd float %ms, 0x3EE4F8B580000000
  %sq  = call float @llvm.sqrt.f32(float %mse)
  %inv = fdiv float 1.0, %sq

  %pw0 = getelementptr inbounds float, ptr addrspace(1) %ptr_w, i64 %i0
  %pw1 = getelementptr inbounds float, ptr addrspace(1) %ptr_w, i64 %i1
  %pw2 = getelementptr inbounds float, ptr addrspace(1) %ptr_w, i64 %i2
  %pw3 = getelementptr inbounds float, ptr addrspace(1) %ptr_w, i64 %i3
  %w0  = load float, ptr addrspace(1) %pw0, align 4
  %w1  = load float, ptr addrspace(1) %pw1, align 4
  %w2  = load float, ptr addrspace(1) %pw2, align 4
  %w3  = load float, ptr addrspace(1) %pw3, align 4

  %m0 = fmul float %x0, %inv
  %m1 = fmul float %x1, %inv
  %m2 = fmul float %x2, %inv
  %m3 = fmul float %x3, %inv
  %n0 = fmul float %m0, %w0
  %n1 = fmul float %m1, %w1
  %n2 = fmul float %m2, %w2
  %n3 = fmul float %m3, %w3

  %do_rope = icmp ne i32 %is_swa, 0
  br i1 %do_rope, label %apply_rope, label %after_rope

apply_rope:
  %lf0  = uitofp i32 %lane to float
  %e0   = fmul float %lf0, 0xBFD2EE7B40000000
  %fr0  = call float @llvm.exp2.f32(float %e0)
  %ang0 = fmul float %posf, %fr0
  %cs0  = call float @llvm.cos.f32(float %ang0)
  %sn0  = call float @llvm.sin.f32(float %ang0)
  %a0c  = fmul float %n0, %cs0
  %a0s  = fmul float %n1, %sn0
  %r0   = fsub float %a0c, %a0s
  %b0c  = fmul float %n1, %cs0
  %r1   = call float @llvm.fma.f32(float %n0, float %sn0, float %b0c)

  %l32  = add i32 %lane, 32
  %lf1  = uitofp i32 %l32 to float
  %e1   = fmul float %lf1, 0xBFD2EE7B40000000
  %fr1  = call float @llvm.exp2.f32(float %e1)
  %ang1 = fmul float %posf, %fr1
  %cs1  = call float @llvm.cos.f32(float %ang1)
  %sn1  = call float @llvm.sin.f32(float %ang1)
  %a1c  = fmul float %n2, %cs1
  %a1s  = fmul float %n3, %sn1
  %r2   = fsub float %a1c, %a1s
  %b1c  = fmul float %n3, %cs1
  %r3   = call float @llvm.fma.f32(float %n2, float %sn1, float %b1c)
  br label %after_rope

after_rope:
  %f0 = phi float [ %n0, %got_pos ], [ %r0, %apply_rope ]
  %f1 = phi float [ %n1, %got_pos ], [ %r1, %apply_rope ]
  %f2 = phi float [ %n2, %got_pos ], [ %r2, %apply_rope ]
  %f3 = phi float [ %n3, %got_pos ], [ %r3, %apply_rope ]
  br i1 %is_q, label %store_q, label %store_kv

store_q:
  store float %f0, ptr addrspace(1) %px0, align 4
  store float %f1, ptr addrspace(1) %px1, align 4
  store float %f2, ptr addrspace(1) %px2, align 4
  store float %f3, ptr addrspace(1) %px3, align 4
  br label %exit

store_kv:
  %has_kv = icmp ne i32 %kv_cap, 0
  br i1 %has_kv, label %wr_kv_chk, label %wr_kbuf

wr_kbuf:
  store float %f0, ptr addrspace(1) %px0, align 4
  store float %f1, ptr addrspace(1) %px1, align 4
  store float %f2, ptr addrspace(1) %px2, align 4
  store float %f3, ptr addrspace(1) %px3, align 4
  br label %exit

wr_kv_chk:
  %pos_lin  = add i32 %pos0, %b
  %slot_swa = and i32 %pos_lin, 2047
  %slot_tr  = add i32 %b, 2048
  %swa_sl   = select i1 %is_tr, i32 %slot_tr, i32 %slot_swa
  %slot     = select i1 %do_rope, i32 %swa_sl, i32 %pos_lin
  %slot_ok  = icmp ult i32 %slot, %kv_cap
  br i1 %slot_ok, label %do_kv, label %exit

do_kv:
  %slot64 = zext i32 %slot to i64
  %kv_row = mul i64 %slot64, %nkv64
  %kv_hi  = add i64 %kv_row, %kh64
  %kv_off = shl i64 %kv_hi, 7
  %pk     = getelementptr inbounds half, ptr addrspace(1) %kv_k, i64 %kv_off
  %h0     = fptrunc float %f0 to half
  %h1     = fptrunc float %f1 to half
  %h2     = fptrunc float %f2 to half
  %h3     = fptrunc float %f3 to half
  %pk0 = getelementptr inbounds half, ptr addrspace(1) %pk, i64 %i0
  %pk1 = getelementptr inbounds half, ptr addrspace(1) %pk, i64 %i1
  %pk2 = getelementptr inbounds half, ptr addrspace(1) %pk, i64 %i2
  %pk3 = getelementptr inbounds half, ptr addrspace(1) %pk, i64 %i3
  store half %h0, ptr addrspace(1) %pk0, align 2
  store half %h1, ptr addrspace(1) %pk1, align 2
  store half %h2, ptr addrspace(1) %pk2, align 2
  store half %h3, ptr addrspace(1) %pk3, align 2

  %pv_in = getelementptr inbounds float, ptr addrspace(1) %v_buf, i64 %k_off
  %pvi0  = getelementptr inbounds float, ptr addrspace(1) %pv_in, i64 %i0
  %pvi1  = getelementptr inbounds float, ptr addrspace(1) %pv_in, i64 %i1
  %pvi2  = getelementptr inbounds float, ptr addrspace(1) %pv_in, i64 %i2
  %pvi3  = getelementptr inbounds float, ptr addrspace(1) %pv_in, i64 %i3
  %v0    = load float, ptr addrspace(1) %pvi0, align 4
  %v1    = load float, ptr addrspace(1) %pvi1, align 4
  %v2    = load float, ptr addrspace(1) %pvi2, align 4
  %v3    = load float, ptr addrspace(1) %pvi3, align 4
  %vh0   = fptrunc float %v0 to half
  %vh1   = fptrunc float %v1 to half
  %vh2   = fptrunc float %v2 to half
  %vh3   = fptrunc float %v3 to half
  %pv    = getelementptr inbounds half, ptr addrspace(1) %kv_v, i64 %kv_off
  %pv0 = getelementptr inbounds half, ptr addrspace(1) %pv, i64 %i0
  %pv1 = getelementptr inbounds half, ptr addrspace(1) %pv, i64 %i1
  %pv2 = getelementptr inbounds half, ptr addrspace(1) %pv, i64 %i2
  %pv3 = getelementptr inbounds half, ptr addrspace(1) %pv, i64 %i3
  store half %vh0, ptr addrspace(1) %pv0, align 2
  store half %vh1, ptr addrspace(1) %pv1, align 2
  store half %vh2, ptr addrspace(1) %pv2, align 2
  store half %vh3, ptr addrspace(1) %pv3, align 2
  br label %exit

exit:
  ret void
}

; 9a. glim_attn_wmma_fa2_w32 — GQA-16 FP16 WMMA FlashAttention-2 + Sigmoid Gate + Direct 16M-Tiled Q8_256!
; WG = 128 (4 waves = 4 query tokens x ALL 16 Q-heads of 1 KV head = 64x KV reuse, S^T = K @ Q^T, O^T = V^T @ P^T, ZERO softmax LDS!)
; Grid: ((B+3)/4) * n_kv * 128, WG: 128 (works for ALL B >= 1, linear + DDTree + SWA-2048 + Global NoPE!)

define internal float @fa2_swap16_f32(float %v, i32 %p16_a) alwaysinline {
  %vi = bitcast float %v to i32
  %ri = call i32 @llvm.amdgcn.ds.bpermute(i32 %p16_a, i32 %vi)
  %rf = bitcast i32 %ri to float
  ret float %rf
}

define internal <16 x half> @fa2_pack_p16(<8 x half> %mine, i32 %p16_a, i32 %half) alwaysinline {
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
define internal <16 x half> @fa2_ld_q16(ptr addrspace(1) %p) alwaysinline {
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

define internal <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pb, i32 %off) alwaysinline {
  %p0 = getelementptr inbounds half, ptr addrspace(3) %pb, i32 %off
  %p1 = getelementptr inbounds half, ptr addrspace(3) %p0, i32 8
  %v0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %v1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r  = shufflevector <8 x half> %v0, <8 x half> %v1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r
}

define internal float @fa2_max8(<8 x float> %v) alwaysinline {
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

define internal { <8 x half>, float } @fa2_exp8_f16(<8 x float> %v, float %m) alwaysinline {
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

define internal void @fa2_load_kv_pair(
    ptr addrspace(1) %kv_k, ptr addrspace(1) %kv_v,
    i64 %nkv64, i64 %kvh64, i64 %ld_d64, i32 %ld_d,
    i32 %tloc0, i32 %sl0, i32 %sl1) alwaysinline {
  %tloc1 = add nuw i32 %tloc0, 1
  %s0_64 = zext i32 %sl0 to i64
  %s1_64 = zext i32 %sl1 to i64
  %r0    = mul i64 %s0_64, %nkv64
  %r1    = mul i64 %s1_64, %nkv64
  %h0    = add i64 %r0, %kvh64
  %h1    = add i64 %r1, %kvh64
  %b0    = shl i64 %h0, 7
  %b1    = shl i64 %h1, 7
  %o0    = add i64 %b0, %ld_d64
  %o1    = add i64 %b1, %ld_d64
  %pk0   = getelementptr inbounds half, ptr addrspace(1) %kv_k, i64 %o0
  %pk1   = getelementptr inbounds half, ptr addrspace(1) %kv_k, i64 %o1
  %pv0   = getelementptr inbounds half, ptr addrspace(1) %kv_v, i64 %o0
  %pv1   = getelementptr inbounds half, ptr addrspace(1) %kv_v, i64 %o1
  %kv0   = load <8 x half>, ptr addrspace(1) %pk0, align 16
  %kv1   = load <8 x half>, ptr addrspace(1) %pk1, align 16
  %vv0   = load <8 x half>, ptr addrspace(1) %pv0, align 16
  %vv1   = load <8 x half>, ptr addrspace(1) %pv1, align 16
  %lk0   = getelementptr inbounds [32 x [136 x half]], ptr addrspace(3) @glim_fk, i32 0, i32 %tloc0, i32 %ld_d
  %lk1   = getelementptr inbounds [32 x [136 x half]], ptr addrspace(3) @glim_fk, i32 0, i32 %tloc1, i32 %ld_d
  store <8 x half> %kv0, ptr addrspace(3) %lk0, align 16
  store <8 x half> %kv1, ptr addrspace(3) %lk1, align 16

  %lp_b  = getelementptr inbounds [128 x [40 x half]], ptr addrspace(3) @glim_fvt, i32 0, i32 %ld_d, i32 %tloc0
  %ve0_0 = extractelement <8 x half> %vv0, i32 0
  %ve1_0 = extractelement <8 x half> %vv1, i32 0
  %vp0_0 = insertelement <2 x half> undef, half %ve0_0, i32 0
  %vp1_0 = insertelement <2 x half> %vp0_0, half %ve1_0, i32 1
  store <2 x half> %vp1_0, ptr addrspace(3) %lp_b, align 4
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

define internal <8 x float> @fa2_mask_lin8(<8 x float> %s, i32 %t0, i32 %k_st, i32 %k_end) alwaysinline {
  %tk_0 = add nuw i32 %t0, 0
  %ok_0a = icmp uge i32 %tk_0, %k_st
  %ok_0b = icmp ult i32 %tk_0, %k_end
  %ok_0  = and i1 %ok_0a, %ok_0b
  %e_0   = extractelement <8 x float> %s, i32 0
  %m_0   = select i1 %ok_0, float %e_0, float 0xFFF0000000000000
  %v_0   = insertelement <8 x float> %s, float %m_0, i32 0
  %tk_1 = add nuw i32 %t0, 2
  %ok_1a = icmp uge i32 %tk_1, %k_st
  %ok_1b = icmp ult i32 %tk_1, %k_end
  %ok_1  = and i1 %ok_1a, %ok_1b
  %e_1   = extractelement <8 x float> %v_0, i32 1
  %m_1   = select i1 %ok_1, float %e_1, float 0xFFF0000000000000
  %v_1   = insertelement <8 x float> %v_0, float %m_1, i32 1
  %tk_2 = add nuw i32 %t0, 4
  %ok_2a = icmp uge i32 %tk_2, %k_st
  %ok_2b = icmp ult i32 %tk_2, %k_end
  %ok_2  = and i1 %ok_2a, %ok_2b
  %e_2   = extractelement <8 x float> %v_1, i32 2
  %m_2   = select i1 %ok_2, float %e_2, float 0xFFF0000000000000
  %v_2   = insertelement <8 x float> %v_1, float %m_2, i32 2
  %tk_3 = add nuw i32 %t0, 6
  %ok_3a = icmp uge i32 %tk_3, %k_st
  %ok_3b = icmp ult i32 %tk_3, %k_end
  %ok_3  = and i1 %ok_3a, %ok_3b
  %e_3   = extractelement <8 x float> %v_2, i32 3
  %m_3   = select i1 %ok_3, float %e_3, float 0xFFF0000000000000
  %v_3   = insertelement <8 x float> %v_2, float %m_3, i32 3
  %tk_4 = add nuw i32 %t0, 8
  %ok_4a = icmp uge i32 %tk_4, %k_st
  %ok_4b = icmp ult i32 %tk_4, %k_end
  %ok_4  = and i1 %ok_4a, %ok_4b
  %e_4   = extractelement <8 x float> %v_3, i32 4
  %m_4   = select i1 %ok_4, float %e_4, float 0xFFF0000000000000
  %v_4   = insertelement <8 x float> %v_3, float %m_4, i32 4
  %tk_5 = add nuw i32 %t0, 10
  %ok_5a = icmp uge i32 %tk_5, %k_st
  %ok_5b = icmp ult i32 %tk_5, %k_end
  %ok_5  = and i1 %ok_5a, %ok_5b
  %e_5   = extractelement <8 x float> %v_4, i32 5
  %m_5   = select i1 %ok_5, float %e_5, float 0xFFF0000000000000
  %v_5   = insertelement <8 x float> %v_4, float %m_5, i32 5
  %tk_6 = add nuw i32 %t0, 12
  %ok_6a = icmp uge i32 %tk_6, %k_st
  %ok_6b = icmp ult i32 %tk_6, %k_end
  %ok_6  = and i1 %ok_6a, %ok_6b
  %e_6   = extractelement <8 x float> %v_5, i32 6
  %m_6   = select i1 %ok_6, float %e_6, float 0xFFF0000000000000
  %v_6   = insertelement <8 x float> %v_5, float %m_6, i32 6
  %tk_7 = add nuw i32 %t0, 14
  %ok_7a = icmp uge i32 %tk_7, %k_st
  %ok_7b = icmp ult i32 %tk_7, %k_end
  %ok_7  = and i1 %ok_7a, %ok_7b
  %e_7   = extractelement <8 x float> %v_6, i32 7
  %m_7   = select i1 %ok_7, float %e_7, float 0xFFF0000000000000
  %v_7   = insertelement <8 x float> %v_6, float %m_7, i32 7
  ret <8 x float> %v_7
}

define internal <8 x float> @fa2_mask_tree8(<8 x float> %s, i32 %t0, i32 %B, i64 %my_m) alwaysinline {
  %tk_0 = add nuw i32 %t0, 0
  %c_0  = icmp ult i32 %tk_0, %B
  %sh_0 = zext i32 %tk_0 to i64
  %bt_0 = lshr i64 %my_m, %sh_0
  %ba_0 = and i64 %bt_0, 1
  %bi_0 = icmp ne i64 %ba_0, 0
  %ok_0 = and i1 %c_0, %bi_0
  %e_0  = extractelement <8 x float> %s, i32 0
  %m_0  = select i1 %ok_0, float %e_0, float 0xFFF0000000000000
  %v_0  = insertelement <8 x float> %s, float %m_0, i32 0
  %tk_1 = add nuw i32 %t0, 2
  %c_1  = icmp ult i32 %tk_1, %B
  %sh_1 = zext i32 %tk_1 to i64
  %bt_1 = lshr i64 %my_m, %sh_1
  %ba_1 = and i64 %bt_1, 1
  %bi_1 = icmp ne i64 %ba_1, 0
  %ok_1 = and i1 %c_1, %bi_1
  %e_1  = extractelement <8 x float> %v_0, i32 1
  %m_1  = select i1 %ok_1, float %e_1, float 0xFFF0000000000000
  %v_1  = insertelement <8 x float> %v_0, float %m_1, i32 1
  %tk_2 = add nuw i32 %t0, 4
  %c_2  = icmp ult i32 %tk_2, %B
  %sh_2 = zext i32 %tk_2 to i64
  %bt_2 = lshr i64 %my_m, %sh_2
  %ba_2 = and i64 %bt_2, 1
  %bi_2 = icmp ne i64 %ba_2, 0
  %ok_2 = and i1 %c_2, %bi_2
  %e_2  = extractelement <8 x float> %v_1, i32 2
  %m_2  = select i1 %ok_2, float %e_2, float 0xFFF0000000000000
  %v_2  = insertelement <8 x float> %v_1, float %m_2, i32 2
  %tk_3 = add nuw i32 %t0, 6
  %c_3  = icmp ult i32 %tk_3, %B
  %sh_3 = zext i32 %tk_3 to i64
  %bt_3 = lshr i64 %my_m, %sh_3
  %ba_3 = and i64 %bt_3, 1
  %bi_3 = icmp ne i64 %ba_3, 0
  %ok_3 = and i1 %c_3, %bi_3
  %e_3  = extractelement <8 x float> %v_2, i32 3
  %m_3  = select i1 %ok_3, float %e_3, float 0xFFF0000000000000
  %v_3  = insertelement <8 x float> %v_2, float %m_3, i32 3
  %tk_4 = add nuw i32 %t0, 8
  %c_4  = icmp ult i32 %tk_4, %B
  %sh_4 = zext i32 %tk_4 to i64
  %bt_4 = lshr i64 %my_m, %sh_4
  %ba_4 = and i64 %bt_4, 1
  %bi_4 = icmp ne i64 %ba_4, 0
  %ok_4 = and i1 %c_4, %bi_4
  %e_4  = extractelement <8 x float> %v_3, i32 4
  %m_4  = select i1 %ok_4, float %e_4, float 0xFFF0000000000000
  %v_4  = insertelement <8 x float> %v_3, float %m_4, i32 4
  %tk_5 = add nuw i32 %t0, 10
  %c_5  = icmp ult i32 %tk_5, %B
  %sh_5 = zext i32 %tk_5 to i64
  %bt_5 = lshr i64 %my_m, %sh_5
  %ba_5 = and i64 %bt_5, 1
  %bi_5 = icmp ne i64 %ba_5, 0
  %ok_5 = and i1 %c_5, %bi_5
  %e_5  = extractelement <8 x float> %v_4, i32 5
  %m_5  = select i1 %ok_5, float %e_5, float 0xFFF0000000000000
  %v_5  = insertelement <8 x float> %v_4, float %m_5, i32 5
  %tk_6 = add nuw i32 %t0, 12
  %c_6  = icmp ult i32 %tk_6, %B
  %sh_6 = zext i32 %tk_6 to i64
  %bt_6 = lshr i64 %my_m, %sh_6
  %ba_6 = and i64 %bt_6, 1
  %bi_6 = icmp ne i64 %ba_6, 0
  %ok_6 = and i1 %c_6, %bi_6
  %e_6  = extractelement <8 x float> %v_5, i32 6
  %m_6  = select i1 %ok_6, float %e_6, float 0xFFF0000000000000
  %v_6  = insertelement <8 x float> %v_5, float %m_6, i32 6
  %tk_7 = add nuw i32 %t0, 14
  %c_7  = icmp ult i32 %tk_7, %B
  %sh_7 = zext i32 %tk_7 to i64
  %bt_7 = lshr i64 %my_m, %sh_7
  %ba_7 = and i64 %bt_7, 1
  %bi_7 = icmp ne i64 %ba_7, 0
  %ok_7 = and i1 %c_7, %bi_7
  %e_7  = extractelement <8 x float> %v_6, i32 7
  %m_7  = select i1 %ok_7, float %e_7, float 0xFFF0000000000000
  %v_7  = insertelement <8 x float> %v_6, float %m_7, i32 7
  ret <8 x float> %v_7
}

define internal <8 x float> @fa2_gate8(
    <8 x float> %ov, float %inv_l, ptr addrspace(1) %pg_base, i64 %d_off, i32 %half) alwaysinline {
  %p0  = getelementptr inbounds float, ptr addrspace(1) %pg_base, i64 %d_off
  %p1  = getelementptr inbounds float, ptr addrspace(1) %p0, i64 4
  %p2  = getelementptr inbounds float, ptr addrspace(1) %p0, i64 8
  %p3  = getelementptr inbounds float, ptr addrspace(1) %p0, i64 12
  %g0  = load <4 x float>, ptr addrspace(1) %p0, align 16
  %g1  = load <4 x float>, ptr addrspace(1) %p1, align 16
  %g2  = load <4 x float>, ptr addrspace(1) %p2, align 16
  %g3  = load <4 x float>, ptr addrspace(1) %p3, align 16
  %ih0 = icmp eq i32 %half, 0
  %e0  = shufflevector <4 x float> %g0, <4 x float> %g1, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
  %o0  = shufflevector <4 x float> %g0, <4 x float> %g1, <4 x i32> <i32 1, i32 3, i32 5, i32 7>
  %e1  = shufflevector <4 x float> %g2, <4 x float> %g3, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
  %o1  = shufflevector <4 x float> %g2, <4 x float> %g3, <4 x i32> <i32 1, i32 3, i32 5, i32 7>
  %s0  = select i1 %ih0, <4 x float> %e0, <4 x float> %o0
  %s1  = select i1 %ih0, <4 x float> %e1, <4 x float> %o1
  %i0  = insertelement <8 x float> undef, float %inv_l, i32 0
  %i8  = shufflevector <8 x float> %i0, <8 x float> undef, <8 x i32> zeroinitializer
  %u   = fmul <8 x float> %ov, %i8

  %gv0 = extractelement <4 x float> %s0, i32 0
  %gv1 = extractelement <4 x float> %s0, i32 1
  %gv2 = extractelement <4 x float> %s0, i32 2
  %gv3 = extractelement <4 x float> %s0, i32 3
  %gv4 = extractelement <4 x float> %s1, i32 0
  %gv5 = extractelement <4 x float> %s1, i32 1
  %gv6 = extractelement <4 x float> %s1, i32 2
  %gv7 = extractelement <4 x float> %s1, i32 3
  %sg0 = call float @sig_f32(float %gv0)
  %sg1 = call float @sig_f32(float %gv1)
  %sg2 = call float @sig_f32(float %gv2)
  %sg3 = call float @sig_f32(float %gv3)
  %sg4 = call float @sig_f32(float %gv4)
  %sg5 = call float @sig_f32(float %gv5)
  %sg6 = call float @sig_f32(float %gv6)
  %sg7 = call float @sig_f32(float %gv7)
  %u0  = extractelement <8 x float> %u, i32 0
  %u1  = extractelement <8 x float> %u, i32 1
  %u2  = extractelement <8 x float> %u, i32 2
  %u3  = extractelement <8 x float> %u, i32 3
  %u4  = extractelement <8 x float> %u, i32 4
  %u5  = extractelement <8 x float> %u, i32 5
  %u6  = extractelement <8 x float> %u, i32 6
  %u7  = extractelement <8 x float> %u, i32 7
  %f0  = fmul float %u0, %sg0
  %f1  = fmul float %u1, %sg1
  %f2  = fmul float %u2, %sg2
  %f3  = fmul float %u3, %sg3
  %f4  = fmul float %u4, %sg4
  %f5  = fmul float %u5, %sg5
  %f6  = fmul float %u6, %sg6
  %f7  = fmul float %u7, %sg7
  %w0  = insertelement <8 x float> undef, float %f0, i32 0
  %w1  = insertelement <8 x float> %w0,   float %f1, i32 1
  %w2  = insertelement <8 x float> %w1,   float %f2, i32 2
  %w3  = insertelement <8 x float> %w2,   float %f3, i32 3
  %w4  = insertelement <8 x float> %w3,   float %f4, i32 4
  %w5  = insertelement <8 x float> %w4,   float %f5, i32 5
  %w6  = insertelement <8 x float> %w5,   float %f6, i32 6
  %w7  = insertelement <8 x float> %w6,   float %f7, i32 7
  ret <8 x float> %w7
}

define internal float @fa2_absmax8(<8 x float> %v) alwaysinline {
  %a  = call <8 x float> @llvm.fabs.v8f32(<8 x float> %v)
  %m  = call float @fa2_max8(<8 x float> %a)
  ret float %m
}

define internal float @fa2_q8_st8(
    <8 x float> %v, float %invq, float %qsc,
    ptr addrspace(1) %x_i8, i32 %b, i32 %blk, i32 %nblk, i32 %kbase) alwaysinline {
  %i0 = insertelement <8 x float> undef, float %invq, i32 0
  %i8 = shufflevector <8 x float> %i0, <8 x float> undef, <8 x i32> zeroinitializer
  %q  = fmul <8 x float> %v, %i8
  %e0 = extractelement <8 x float> %q, i32 0
  %r0 = call float @llvm.rint.f32(float %e0)
  %c0 = call float @llvm.minnum.f32(float %r0, float 127.0)
  %d0 = call float @llvm.maxnum.f32(float %c0, float -127.0)
  %qi0 = fptosi float %d0 to i32
  %b0 = trunc i32 %qi0 to i8
  %k0 = add nuw i32 %kbase, 0
  %o0 = call i64 @x16_i8_off(i32 %b, i32 %blk, i32 %nblk, i32 %k0)
  %p0 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %o0
  store i8 %b0, ptr addrspace(1) %p0, align 1

  %e1 = extractelement <8 x float> %q, i32 1
  %r1 = call float @llvm.rint.f32(float %e1)
  %c1 = call float @llvm.minnum.f32(float %r1, float 127.0)
  %d1 = call float @llvm.maxnum.f32(float %c1, float -127.0)
  %qi1 = fptosi float %d1 to i32
  %b1 = trunc i32 %qi1 to i8
  %k1 = add nuw i32 %kbase, 2
  %o1 = call i64 @x16_i8_off(i32 %b, i32 %blk, i32 %nblk, i32 %k1)
  %p1 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %o1
  store i8 %b1, ptr addrspace(1) %p1, align 1

  %e2 = extractelement <8 x float> %q, i32 2
  %r2 = call float @llvm.rint.f32(float %e2)
  %c2 = call float @llvm.minnum.f32(float %r2, float 127.0)
  %d2 = call float @llvm.maxnum.f32(float %c2, float -127.0)
  %qi2 = fptosi float %d2 to i32
  %b2 = trunc i32 %qi2 to i8
  %k2 = add nuw i32 %kbase, 4
  %o2 = call i64 @x16_i8_off(i32 %b, i32 %blk, i32 %nblk, i32 %k2)
  %p2 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %o2
  store i8 %b2, ptr addrspace(1) %p2, align 1

  %e3 = extractelement <8 x float> %q, i32 3
  %r3 = call float @llvm.rint.f32(float %e3)
  %c3 = call float @llvm.minnum.f32(float %r3, float 127.0)
  %d3 = call float @llvm.maxnum.f32(float %c3, float -127.0)
  %qi3 = fptosi float %d3 to i32
  %b3 = trunc i32 %qi3 to i8
  %k3 = add nuw i32 %kbase, 6
  %o3 = call i64 @x16_i8_off(i32 %b, i32 %blk, i32 %nblk, i32 %k3)
  %p3 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %o3
  store i8 %b3, ptr addrspace(1) %p3, align 1

  %e4 = extractelement <8 x float> %q, i32 4
  %r4 = call float @llvm.rint.f32(float %e4)
  %c4 = call float @llvm.minnum.f32(float %r4, float 127.0)
  %d4 = call float @llvm.maxnum.f32(float %c4, float -127.0)
  %qi4 = fptosi float %d4 to i32
  %b4 = trunc i32 %qi4 to i8
  %k4 = add nuw i32 %kbase, 8
  %o4 = call i64 @x16_i8_off(i32 %b, i32 %blk, i32 %nblk, i32 %k4)
  %p4 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %o4
  store i8 %b4, ptr addrspace(1) %p4, align 1

  %e5 = extractelement <8 x float> %q, i32 5
  %r5 = call float @llvm.rint.f32(float %e5)
  %c5 = call float @llvm.minnum.f32(float %r5, float 127.0)
  %d5 = call float @llvm.maxnum.f32(float %c5, float -127.0)
  %qi5 = fptosi float %d5 to i32
  %b5 = trunc i32 %qi5 to i8
  %k5 = add nuw i32 %kbase, 10
  %o5 = call i64 @x16_i8_off(i32 %b, i32 %blk, i32 %nblk, i32 %k5)
  %p5 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %o5
  store i8 %b5, ptr addrspace(1) %p5, align 1

  %e6 = extractelement <8 x float> %q, i32 6
  %r6 = call float @llvm.rint.f32(float %e6)
  %c6 = call float @llvm.minnum.f32(float %r6, float 127.0)
  %d6 = call float @llvm.maxnum.f32(float %c6, float -127.0)
  %qi6 = fptosi float %d6 to i32
  %b6 = trunc i32 %qi6 to i8
  %k6 = add nuw i32 %kbase, 12
  %o6 = call i64 @x16_i8_off(i32 %b, i32 %blk, i32 %nblk, i32 %k6)
  %p6 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %o6
  store i8 %b6, ptr addrspace(1) %p6, align 1

  %e7 = extractelement <8 x float> %q, i32 7
  %r7 = call float @llvm.rint.f32(float %e7)
  %c7 = call float @llvm.minnum.f32(float %r7, float 127.0)
  %d7 = call float @llvm.maxnum.f32(float %c7, float -127.0)
  %qi7 = fptosi float %d7 to i32
  %b7 = trunc i32 %qi7 to i8
  %k7 = add nuw i32 %kbase, 14
  %o7 = call i64 @x16_i8_off(i32 %b, i32 %blk, i32 %nblk, i32 %k7)
  %p7 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %o7
  store i8 %b7, ptr addrspace(1) %p7, align 1

  %f0 = sitofp i32 %qi0 to float
  %f1 = sitofp i32 %qi1 to float
  %f2 = sitofp i32 %qi2 to float
  %f3 = sitofp i32 %qi3 to float
  %f4 = sitofp i32 %qi4 to float
  %f5 = sitofp i32 %qi5 to float
  %f6 = sitofp i32 %qi6 to float
  %f7 = sitofp i32 %qi7 to float
  %u0 = fmul float %f0, %qsc
  %u1 = fmul float %f1, %qsc
  %u2 = fmul float %f2, %qsc
  %u3 = fmul float %f3, %qsc
  %u4 = fmul float %f4, %qsc
  %u5 = fmul float %f5, %qsc
  %u6 = fmul float %f6, %qsc
  %u7 = fmul float %f7, %qsc
  %a01 = fadd float %u0, %u1
  %a23 = fadd float %u2, %u3
  %a45 = fadd float %u4, %u5
  %a67 = fadd float %u6, %u7
  %a03 = fadd float %a01, %a23
  %a47 = fadd float %a45, %a67
  %tot = fadd float %a03, %a47
  ret float %tot
}

define amdgpu_kernel void @glim_attn_wmma_fa2_w32(
    ptr addrspace(1) noalias readonly %q_buf,
    ptr addrspace(1) noalias readonly %gate_buf,
    ptr addrspace(1) noalias readonly %kv_k,
    ptr addrspace(1) noalias readonly %kv_v,
    ptr addrspace(1) noalias writeonly %x_i8,
    ptr addrspace(1) noalias writeonly %x_sc,
    ptr addrspace(1) noalias writeonly %x_sum256,
    ptr addrspace(1) noalias readonly %tree_depth,
    ptr addrspace(1) noalias readonly %tree_mask,
    i32 %pos0, i32 %B, i32 %n_q, i32 %n_kv, i32 %is_swa, i32 %q_stride) #7 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %l16   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4
  %p16_x = xor i32 %lane, 16
  %p16_a = shl nuw i32 %p16_x, 2

  %t4    = udiv i32 %gid, %n_kv
  %kvh   = urem i32 %gid, %n_kv
  %b0    = shl i32 %t4, 2
  %ok    = icmp ult i32 %b0, %B
  br i1 %ok, label %work, label %exit

work:
  %Bm1   = sub i32 %B, 1
  %bw    = add i32 %b0, %wave
  %w_ok  = icmp ult i32 %bw, %B
  %b_cl  = select i1 %w_ok, i32 %bw, i32 %Bm1
  %b_cl64 = zext i32 %b_cl to i64

  %nblk  = lshr i32 %n_q, 1
  %kvh16 = shl i32 %kvh, 4
  %hq    = add i32 %kvh16, %l16
  %blk   = lshr i32 %hq, 1
  %is_tr = icmp ne ptr addrspace(1) %tree_mask, null
  %is_w  = icmp ne i32 %is_swa, 0
  br i1 %is_tr, label %ld_tr, label %no_tr

ld_tr:
  %ptd  = getelementptr inbounds i32, ptr addrspace(1) %tree_depth, i64 %b_cl64
  %ptm  = getelementptr inbounds i64, ptr addrspace(1) %tree_mask,  i64 %b_cl64
  %tdv  = load i32, ptr addrspace(1) %ptd, align 4
  %tmv  = load i64, ptr addrspace(1) %ptm, align 8
  br label %got_tr

no_tr:
  br label %got_tr

got_tr:
  %rel_p = phi i32 [ %tdv, %ld_tr ], [ %b_cl, %no_tr ]
  %my_m  = phi i64 [ %tmv, %ld_tr ], [ 0,     %no_tr ]
  %qpos  = add i32 %pos0, %rel_p
  %gt_w  = icmp ugt i32 %qpos, 2047
  %sw_s  = sub i32 %qpos, 2047
  %ks0   = select i1 %gt_w, i32 %sw_s, i32 0
  %k_st  = select i1 %is_w, i32 %ks0, i32 0
  %ke0   = add i32 %qpos, 1
  %k_end = select i1 %is_tr, i32 %pos0, i32 %ke0

  ; WG-wide prefix bounds [k_wg_lo .. k_wg_hi)
  %b3_r    = add i32 %b0, 3
  %b3_ok   = icmp ult i32 %b3_r, %B
  %b3_cl   = select i1 %b3_ok, i32 %b3_r, i32 %Bm1
  %p_lin0  = add i32 %pos0, %b0
  %p_lo    = select i1 %is_tr, i32 %pos0, i32 %p_lin0
  %gt_wgl  = icmp ugt i32 %p_lo, 2047
  %sw_wgl  = sub i32 %p_lo, 2047
  %kwl0    = select i1 %gt_wgl, i32 %sw_wgl, i32 0
  %k_wg_lo = select i1 %is_w, i32 %kwl0, i32 0
  %p_lin3  = add i32 %pos0, %b3_cl
  %p_lin3p = add i32 %p_lin3, 1
  %k_wg_hi = select i1 %is_tr, i32 %pos0, i32 %p_lin3p
  %kwh_m1  = sub i32 %k_wg_hi, 1

  ; Load Q[b_cl, hq, 0..127] ONCE into 8 x <16 x half> VGPRs!
  %nq64  = zext i32 %n_q to i64
  %nkv64 = zext i32 %n_kv to i64
  %hq64  = zext i32 %hq to i64
  %kvh64 = zext i32 %kvh to i64
  %qs64  = zext i32 %q_stride to i64
  %has_s = icmp ne i32 %q_stride, 0
  %ost   = shl i64 %nq64, 7
  %qst   = select i1 %has_s, i64 %qs64, i64 %ost
  %q_rb  = mul i64 %b_cl64, %qst
  %h_off = shl i64 %hq64, 7
  %q_off = add i64 %q_rb, %h_off
  %pq0   = getelementptr inbounds float, ptr addrspace(1) %q_buf, i64 %q_off
  %q0    = call <16 x half> @fa2_ld_q16(ptr addrspace(1) %pq0)
  %pq1   = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 16
  %q1    = call <16 x half> @fa2_ld_q16(ptr addrspace(1) %pq1)
  %pq2   = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 32
  %q2    = call <16 x half> @fa2_ld_q16(ptr addrspace(1) %pq2)
  %pq3   = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 48
  %q3    = call <16 x half> @fa2_ld_q16(ptr addrspace(1) %pq3)
  %pq4   = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 64
  %q4    = call <16 x half> @fa2_ld_q16(ptr addrspace(1) %pq4)
  %pq5   = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 80
  %q5    = call <16 x half> @fa2_ld_q16(ptr addrspace(1) %pq5)
  %pq6   = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 96
  %q6    = call <16 x half> @fa2_ld_q16(ptr addrspace(1) %pq6)
  %pq7   = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 112
  %q7    = call <16 x half> @fa2_ld_q16(ptr addrspace(1) %pq7)

  ; Collaborative KV loader indices (WG=128 -> 8 groups x 16 threads, each thread loads 4 tokens x 8 halfs!)
  %ld_g   = lshr i32 %tid, 4
  %ld_t0  = shl nuw i32 %ld_g, 2
  %ld_t2  = add nuw i32 %ld_t0, 2
  %ld_d8  = and i32 %tid, 15
  %ld_d   = shl nuw i32 %ld_d8, 3
  %ld_d64 = zext i32 %ld_d to i64
  %l16_hi = add nuw i32 %l16, 16
  %pk_lo  = getelementptr inbounds [32 x [136 x half]], ptr addrspace(3) @glim_fk,  i32 0, i32 %l16,    i32 0
  %pk_hi  = getelementptr inbounds [32 x [136 x half]], ptr addrspace(3) @glim_fk,  i32 0, i32 %l16_hi, i32 0
  %pvt_0  = getelementptr inbounds [128 x [40 x half]], ptr addrspace(3) @glim_fvt, i32 0, i32 %l16,    i32 0

  %has_pf = icmp ult i32 %k_wg_lo, %k_wg_hi
  %pf_len = sub i32 %k_wg_hi, %k_wg_lo
  %pf_p31 = add nuw i32 %pf_len, 31
  %n_pf0  = lshr i32 %pf_p31, 5
  %n_pf   = select i1 %has_pf, i32 %n_pf0, i32 0
  %tr_p31 = add nuw i32 %B, 31
  %n_tr0  = lshr i32 %tr_p31, 5
  %n_tr   = select i1 %is_tr, i32 %n_tr0, i32 0
  %n_tot  = add nuw i32 %n_pf, %n_tr
  %has_t  = icmp ne i32 %n_tot, 0
  br i1 %has_t, label %t_loop, label %epilogue

t_loop:
  %ti = phi i32        [ 0,               %got_tr ], [ %ti_n, %t_next ]
  %m  = phi float      [ -1.0e30,         %got_tr ], [ %m_n,  %t_next ]
  %l  = phi float      [ 0.0,             %got_tr ], [ %l_n,  %t_next ]
  %o0 = phi <8 x float> [ zeroinitializer, %got_tr ], [ %o0_n, %t_next ]
  %o1 = phi <8 x float> [ zeroinitializer, %got_tr ], [ %o1_n, %t_next ]
  %o2 = phi <8 x float> [ zeroinitializer, %got_tr ], [ %o2_n, %t_next ]
  %o3 = phi <8 x float> [ zeroinitializer, %got_tr ], [ %o3_n, %t_next ]
  %o4 = phi <8 x float> [ zeroinitializer, %got_tr ], [ %o4_n, %t_next ]
  %o5 = phi <8 x float> [ zeroinitializer, %got_tr ], [ %o5_n, %t_next ]
  %o6 = phi <8 x float> [ zeroinitializer, %got_tr ], [ %o6_n, %t_next ]
  %o7 = phi <8 x float> [ zeroinitializer, %got_tr ], [ %o7_n, %t_next ]

  %in_tr = icmp uge i32 %ti, %n_pf
  br i1 %in_tr, label %ld_kv_tr, label %ld_kv_pf

ld_kv_pf:
  %pf_sh = shl nuw i32 %ti, 5
  %tb_pf = add nuw i32 %k_wg_lo, %pf_sh
  %gt0   = add nuw i32 %tb_pf, %ld_t0
  %gt1   = add nuw i32 %gt0, 1
  %gt2   = add nuw i32 %gt0, 2
  %gt3   = add nuw i32 %gt0, 3
  %c0    = icmp ult i32 %gt0, %k_wg_hi
  %c1    = icmp ult i32 %gt1, %k_wg_hi
  %c2    = icmp ult i32 %gt2, %k_wg_hi
  %c3    = icmp ult i32 %gt3, %k_wg_hi
  %cl0   = select i1 %c0, i32 %gt0, i32 %kwh_m1
  %cl1   = select i1 %c1, i32 %gt1, i32 %kwh_m1
  %cl2   = select i1 %c2, i32 %gt2, i32 %kwh_m1
  %cl3   = select i1 %c3, i32 %gt3, i32 %kwh_m1
  %s0m   = and i32 %cl0, 2047
  %s1m   = and i32 %cl1, 2047
  %s2m   = and i32 %cl2, 2047
  %s3m   = and i32 %cl3, 2047
  %psl0  = select i1 %is_w, i32 %s0m, i32 %cl0
  %psl1  = select i1 %is_w, i32 %s1m, i32 %cl1
  %psl2  = select i1 %is_w, i32 %s2m, i32 %cl2
  %psl3  = select i1 %is_w, i32 %s3m, i32 %cl3
  br label %do_ld_kv

ld_kv_tr:
  %tri   = sub nuw i32 %ti, %n_pf
  %tb_tr = shl nuw i32 %tri, 5
  %tj0   = add nuw i32 %tb_tr, %ld_t0
  %tj1   = add nuw i32 %tj0, 1
  %tj2   = add nuw i32 %tj0, 2
  %tj3   = add nuw i32 %tj0, 3
  %tc0   = icmp ult i32 %tj0, %B
  %tc1   = icmp ult i32 %tj1, %B
  %tc2   = icmp ult i32 %tj2, %B
  %tc3   = icmp ult i32 %tj3, %B
  %tcl0  = select i1 %tc0, i32 %tj0, i32 %Bm1
  %tcl1  = select i1 %tc1, i32 %tj1, i32 %Bm1
  %tcl2  = select i1 %tc2, i32 %tj2, i32 %Bm1
  %tcl3  = select i1 %tc3, i32 %tj3, i32 %Bm1
  %ts0s  = add nuw i32 %tcl0, 2048
  %ts1s  = add nuw i32 %tcl1, 2048
  %ts2s  = add nuw i32 %tcl2, 2048
  %ts3s  = add nuw i32 %tcl3, 2048
  %ts0g  = add nuw i32 %pos0, %tcl0
  %ts1g  = add nuw i32 %pos0, %tcl1
  %ts2g  = add nuw i32 %pos0, %tcl2
  %ts3g  = add nuw i32 %pos0, %tcl3
  %tsl0  = select i1 %is_w, i32 %ts0s, i32 %ts0g
  %tsl1  = select i1 %is_w, i32 %ts1s, i32 %ts1g
  %tsl2  = select i1 %is_w, i32 %ts2s, i32 %ts2g
  %tsl3  = select i1 %is_w, i32 %ts3s, i32 %ts3g
  br label %do_ld_kv

do_ld_kv:
  %tb  = phi i32 [ %tb_pf, %ld_kv_pf ], [ %tb_tr, %ld_kv_tr ]
  %sl0 = phi i32 [ %psl0,  %ld_kv_pf ], [ %tsl0,  %ld_kv_tr ]
  %sl1 = phi i32 [ %psl1,  %ld_kv_pf ], [ %tsl1,  %ld_kv_tr ]
  %sl2 = phi i32 [ %psl2,  %ld_kv_pf ], [ %tsl2,  %ld_kv_tr ]
  %sl3 = phi i32 [ %psl3,  %ld_kv_pf ], [ %tsl3,  %ld_kv_tr ]
  call void @fa2_load_kv_pair(ptr addrspace(1) %kv_k, ptr addrspace(1) %kv_v, i64 %nkv64, i64 %kvh64, i64 %ld_d64, i32 %ld_d, i32 %ld_t0, i32 %sl0, i32 %sl1)
  call void @fa2_load_kv_pair(ptr addrspace(1) %kv_k, ptr addrspace(1) %kv_v, i64 %nkv64, i64 %kvh64, i64 %ld_d64, i32 %ld_d, i32 %ld_t2, i32 %sl2, i32 %sl3)
  call void @wg_barrier()

  br i1 %w_ok, label %t_wmma, label %t_next

t_wmma:
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %k0a = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pk_lo, i32 0)
  %k0b = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pk_hi, i32 0)
  %s0a = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k0a, <16 x half> %q0, <8 x float> zeroinitializer)
  %s0b = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k0b, <16 x half> %q0, <8 x float> zeroinitializer)
  %k1a = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pk_lo, i32 16)
  %k1b = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pk_hi, i32 16)
  %s1a = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k1a, <16 x half> %q1, <8 x float> %s0a)
  %s1b = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k1b, <16 x half> %q1, <8 x float> %s0b)
  %k2a = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pk_lo, i32 32)
  %k2b = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pk_hi, i32 32)
  %s2a = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k2a, <16 x half> %q2, <8 x float> %s1a)
  %s2b = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k2b, <16 x half> %q2, <8 x float> %s1b)
  %k3a = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pk_lo, i32 48)
  %k3b = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pk_hi, i32 48)
  %s3a = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k3a, <16 x half> %q3, <8 x float> %s2a)
  %s3b = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k3b, <16 x half> %q3, <8 x float> %s2b)
  %k4a = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pk_lo, i32 64)
  %k4b = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pk_hi, i32 64)
  %s4a = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k4a, <16 x half> %q4, <8 x float> %s3a)
  %s4b = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k4b, <16 x half> %q4, <8 x float> %s3b)
  %k5a = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pk_lo, i32 80)
  %k5b = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pk_hi, i32 80)
  %s5a = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k5a, <16 x half> %q5, <8 x float> %s4a)
  %s5b = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k5b, <16 x half> %q5, <8 x float> %s4b)
  %k6a = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pk_lo, i32 96)
  %k6b = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pk_hi, i32 96)
  %s6a = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k6a, <16 x half> %q6, <8 x float> %s5a)
  %s6b = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k6b, <16 x half> %q6, <8 x float> %s5b)
  %k7a = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pk_lo, i32 112)
  %k7b = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pk_hi, i32 112)
  %slo0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k7a, <16 x half> %q7, <8 x float> %s6a)
  %shi0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k7b, <16 x half> %q7, <8 x float> %s6b)
  call void @llvm.amdgcn.sched.barrier(i32 0)

  br i1 %in_tr, label %msk_tr, label %chk_lin

chk_lin:
  %tb_end = add nuw i32 %tb, 32
  %fast_a = icmp uge i32 %tb, %k_st
  %fast_b = icmp ule i32 %tb_end, %k_end
  %is_fst = and i1 %fast_a, %fast_b
  br i1 %is_fst, label %t_sm, label %msk_lin

msk_lin:
  %t0_l  = add nuw i32 %tb, %half
  %t1_l  = add nuw i32 %t0_l, 16
  %slo_l = call <8 x float> @fa2_mask_lin8(<8 x float> %slo0, i32 %t0_l, i32 %k_st, i32 %k_end)
  %shi_l = call <8 x float> @fa2_mask_lin8(<8 x float> %shi0, i32 %t1_l, i32 %k_st, i32 %k_end)
  br label %t_sm

msk_tr:
  %t0_t  = add nuw i32 %tb, %half
  %t1_t  = add nuw i32 %t0_t, 16
  %slo_t = call <8 x float> @fa2_mask_tree8(<8 x float> %slo0, i32 %t0_t, i32 %B, i64 %my_m)
  %shi_t = call <8 x float> @fa2_mask_tree8(<8 x float> %shi0, i32 %t1_t, i32 %B, i64 %my_m)
  br label %t_sm

t_sm:
  %slo   = phi <8 x float> [ %slo0, %chk_lin ], [ %slo_l, %msk_lin ], [ %slo_t, %msk_tr ]
  %shi   = phi <8 x float> [ %shi0, %chk_lin ], [ %shi_l, %msk_lin ], [ %shi_t, %msk_tr ]
  %lm0   = call float @fa2_max8(<8 x float> %slo)
  %lm1   = call float @fa2_max8(<8 x float> %shi)
  %lm01  = call float @llvm.maxnum.f32(float %lm0, float %lm1)
  %lm_o  = call float @fa2_swap16_f32(float %lm01, i32 %p16_a)
  %tm_b  = call float @llvm.maxnum.f32(float %lm01, float %lm_o)
  %m_new = call float @llvm.maxnum.f32(float %m, float %tm_b)
  %dm    = fsub float %m, %m_new
  %alpha = call float @llvm.exp2.f32(float %dm)

  %ep0   = call { <8 x half>, float } @fa2_exp8_f16(<8 x float> %slo, float %m_new)
  %ep1   = call { <8 x half>, float } @fa2_exp8_f16(<8 x float> %shi, float %m_new)
  %p0h8  = extractvalue { <8 x half>, float } %ep0, 0
  %ls0   = extractvalue { <8 x half>, float } %ep0, 1
  %p1h8  = extractvalue { <8 x half>, float } %ep1, 0
  %ls1   = extractvalue { <8 x half>, float } %ep1, 1
  %ls01  = fadd float %ls0, %ls1
  %ls_o  = call float @fa2_swap16_f32(float %ls01, i32 %p16_a)
  %ls_t  = fadd float %ls01, %ls_o
  %l_new = call float @llvm.fma.f32(float %l, float %alpha, float %ls_t)

  %p0_16 = call <16 x half> @fa2_pack_p16(<8 x half> %p0h8, i32 %p16_a, i32 %half)
  %p1_16 = call <16 x half> @fa2_pack_p16(<8 x half> %p1h8, i32 %p16_a, i32 %half)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %need_sc = fcmp one float %m_new, %m
  br i1 %need_sc, label %pv_sc, label %pv_go

pv_sc:
  %a0    = insertelement <8 x float> undef, float %alpha, i32 0
  %a8    = shufflevector <8 x float> %a0, <8 x float> undef, <8 x i32> zeroinitializer
  %sc_0  = fmul <8 x float> %o0, %a8
  %sc_1  = fmul <8 x float> %o1, %a8
  %sc_2  = fmul <8 x float> %o2, %a8
  %sc_3  = fmul <8 x float> %o3, %a8
  %sc_4  = fmul <8 x float> %o4, %a8
  %sc_5  = fmul <8 x float> %o5, %a8
  %sc_6  = fmul <8 x float> %o6, %a8
  %sc_7  = fmul <8 x float> %o7, %a8
  br label %pv_go

pv_go:
  %os_0  = phi <8 x float> [ %o0, %t_sm ], [ %sc_0, %pv_sc ]
  %os_1  = phi <8 x float> [ %o1, %t_sm ], [ %sc_1, %pv_sc ]
  %os_2  = phi <8 x float> [ %o2, %t_sm ], [ %sc_2, %pv_sc ]
  %os_3  = phi <8 x float> [ %o3, %t_sm ], [ %sc_3, %pv_sc ]
  %os_4  = phi <8 x float> [ %o4, %t_sm ], [ %sc_4, %pv_sc ]
  %os_5  = phi <8 x float> [ %o5, %t_sm ], [ %sc_5, %pv_sc ]
  %os_6  = phi <8 x float> [ %o6, %t_sm ], [ %sc_6, %pv_sc ]
  %os_7  = phi <8 x float> [ %o7, %t_sm ], [ %sc_7, %pv_sc ]
  ; Phase 1: 8 back-to-back p0 WMMAs (0 RAW stalls!)
  %v0_0  = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pvt_0, i32 0)
  %o1_0  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_0, <16 x half> %p0_16, <8 x float> %os_0)
  %v0_1  = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pvt_0, i32 640)
  %o1_1  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_1, <16 x half> %p0_16, <8 x float> %os_1)
  %v0_2  = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pvt_0, i32 1280)
  %o1_2  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_2, <16 x half> %p0_16, <8 x float> %os_2)
  %v0_3  = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pvt_0, i32 1920)
  %o1_3  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_3, <16 x half> %p0_16, <8 x float> %os_3)
  %v0_4  = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pvt_0, i32 2560)
  %o1_4  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_4, <16 x half> %p0_16, <8 x float> %os_4)
  %v0_5  = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pvt_0, i32 3200)
  %o1_5  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_5, <16 x half> %p0_16, <8 x float> %os_5)
  %v0_6  = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pvt_0, i32 3840)
  %o1_6  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_6, <16 x half> %p0_16, <8 x float> %os_6)
  %v0_7  = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pvt_0, i32 4480)
  %o1_7  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_7, <16 x half> %p0_16, <8 x float> %os_7)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  ; Phase 2: 8 back-to-back p1 WMMAs (0 RAW stalls!)
  %v1_0  = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pvt_0, i32 16)
  %ob_0  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_0, <16 x half> %p1_16, <8 x float> %o1_0)
  %v1_1  = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pvt_0, i32 656)
  %ob_1  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_1, <16 x half> %p1_16, <8 x float> %o1_1)
  %v1_2  = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pvt_0, i32 1296)
  %ob_2  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_2, <16 x half> %p1_16, <8 x float> %o1_2)
  %v1_3  = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pvt_0, i32 1936)
  %ob_3  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_3, <16 x half> %p1_16, <8 x float> %o1_3)
  %v1_4  = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pvt_0, i32 2576)
  %ob_4  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_4, <16 x half> %p1_16, <8 x float> %o1_4)
  %v1_5  = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pvt_0, i32 3216)
  %ob_5  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_5, <16 x half> %p1_16, <8 x float> %o1_5)
  %v1_6  = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pvt_0, i32 3856)
  %ob_6  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_6, <16 x half> %p1_16, <8 x float> %o1_6)
  %v1_7  = call <16 x half> @fa2_ld_lds16(ptr addrspace(3) %pvt_0, i32 4496)
  %ob_7  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_7, <16 x half> %p1_16, <8 x float> %o1_7)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br label %t_next

t_next:
  %m_n  = phi float      [ %m,  %do_ld_kv ], [ %m_new, %pv_go ]
  %l_n  = phi float      [ %l,  %do_ld_kv ], [ %l_new, %pv_go ]
  %o0_n = phi <8 x float> [ %o0, %do_ld_kv ], [ %ob_0,  %pv_go ]
  %o1_n = phi <8 x float> [ %o1, %do_ld_kv ], [ %ob_1,  %pv_go ]
  %o2_n = phi <8 x float> [ %o2, %do_ld_kv ], [ %ob_2,  %pv_go ]
  %o3_n = phi <8 x float> [ %o3, %do_ld_kv ], [ %ob_3,  %pv_go ]
  %o4_n = phi <8 x float> [ %o4, %do_ld_kv ], [ %ob_4,  %pv_go ]
  %o5_n = phi <8 x float> [ %o5, %do_ld_kv ], [ %ob_5,  %pv_go ]
  %o6_n = phi <8 x float> [ %o6, %do_ld_kv ], [ %ob_6,  %pv_go ]
  %o7_n = phi <8 x float> [ %o7, %do_ld_kv ], [ %ob_7,  %pv_go ]
  call void @wg_barrier()
  %ti_n = add nuw i32 %ti, 1
  %more = icmp ult i32 %ti_n, %n_tot
  br i1 %more, label %t_loop, label %epilogue

epilogue:
  %fl  = phi float      [ 0.0,             %got_tr ], [ %l_n,  %t_next ]
  %fo0 = phi <8 x float> [ zeroinitializer, %got_tr ], [ %o0_n, %t_next ]
  %fo1 = phi <8 x float> [ zeroinitializer, %got_tr ], [ %o1_n, %t_next ]
  %fo2 = phi <8 x float> [ zeroinitializer, %got_tr ], [ %o2_n, %t_next ]
  %fo3 = phi <8 x float> [ zeroinitializer, %got_tr ], [ %o3_n, %t_next ]
  %fo4 = phi <8 x float> [ zeroinitializer, %got_tr ], [ %o4_n, %t_next ]
  %fo5 = phi <8 x float> [ zeroinitializer, %got_tr ], [ %o5_n, %t_next ]
  %fo6 = phi <8 x float> [ zeroinitializer, %got_tr ], [ %o6_n, %t_next ]
  %fo7 = phi <8 x float> [ zeroinitializer, %got_tr ], [ %o7_n, %t_next ]
  br i1 %w_ok, label %do_ep, label %exit

do_ep:
  ; Pure Wave-Register Sigmoid Gate + 16M-Tiled Q8_256 (ZERO LDS, ZERO barriers!)
  %inv_l = fdiv float 1.0, %fl
  %pg_b  = getelementptr inbounds float, ptr addrspace(1) %gate_buf, i64 %q_off
  %r0 = call <8 x float> @fa2_gate8(<8 x float> %fo0, float %inv_l, ptr addrspace(1) %pg_b, i64 0,   i32 %half)
  %r1 = call <8 x float> @fa2_gate8(<8 x float> %fo1, float %inv_l, ptr addrspace(1) %pg_b, i64 16,  i32 %half)
  %r2 = call <8 x float> @fa2_gate8(<8 x float> %fo2, float %inv_l, ptr addrspace(1) %pg_b, i64 32,  i32 %half)
  %r3 = call <8 x float> @fa2_gate8(<8 x float> %fo3, float %inv_l, ptr addrspace(1) %pg_b, i64 48,  i32 %half)
  %r4 = call <8 x float> @fa2_gate8(<8 x float> %fo4, float %inv_l, ptr addrspace(1) %pg_b, i64 64,  i32 %half)
  %r5 = call <8 x float> @fa2_gate8(<8 x float> %fo5, float %inv_l, ptr addrspace(1) %pg_b, i64 80,  i32 %half)
  %r6 = call <8 x float> @fa2_gate8(<8 x float> %fo6, float %inv_l, ptr addrspace(1) %pg_b, i64 96,  i32 %half)
  %r7 = call <8 x float> @fa2_gate8(<8 x float> %fo7, float %inv_l, ptr addrspace(1) %pg_b, i64 112, i32 %half)

  %am0 = call float @fa2_absmax8(<8 x float> %r0)
  %am1 = call float @fa2_absmax8(<8 x float> %r1)
  %am2 = call float @fa2_absmax8(<8 x float> %r2)
  %am3 = call float @fa2_absmax8(<8 x float> %r3)
  %am4 = call float @fa2_absmax8(<8 x float> %r4)
  %am5 = call float @fa2_absmax8(<8 x float> %r5)
  %am6 = call float @fa2_absmax8(<8 x float> %r6)
  %am7 = call float @fa2_absmax8(<8 x float> %r7)
  %am01 = call float @llvm.maxnum.f32(float %am0, float %am1)
  %am23 = call float @llvm.maxnum.f32(float %am2, float %am3)
  %am45 = call float @llvm.maxnum.f32(float %am4, float %am5)
  %am67 = call float @llvm.maxnum.f32(float %am6, float %am7)
  %am03 = call float @llvm.maxnum.f32(float %am01, float %am23)
  %am47 = call float @llvm.maxnum.f32(float %am45, float %am67)
  %am_l = call float @llvm.maxnum.f32(float %am03, float %am47)
  ; Reduce across the 4 lanes of Q8_256 block (lane^1 = mate head, lane^16 = even/odd half)
  %ami  = bitcast float %am_l to i32
  %ams  = call i32 @llvm.amdgcn.ds.swizzle(i32 %ami, i32 1055)
  %amf  = bitcast i32 %ams to float
  %am_h = call float @llvm.maxnum.f32(float %am_l, float %amf)
  %am_o = call float @fa2_swap16_f32(float %am_h, i32 %p16_a)
  %amax = call float @llvm.maxnum.f32(float %am_h, float %am_o)

  %qsc  = fmul float %amax, 0x3F80204080000000
  %posm = fcmp ogt float %amax, 0.0
  %inv0 = fdiv float 127.0, %amax
  %invq = select i1 %posm, float %inv0, float 0.0

  %oddh = and i32 %l16, 1
  %o128 = shl nuw i32 %oddh, 7
  %kb0  = add nuw i32 %o128, %half
  %kb1  = add nuw i32 %kb0, 16
  %kb2  = add nuw i32 %kb0, 32
  %kb3  = add nuw i32 %kb0, 48
  %kb4  = add nuw i32 %kb0, 64
  %kb5  = add nuw i32 %kb0, 80
  %kb6  = add nuw i32 %kb0, 96
  %kb7  = add nuw i32 %kb0, 112
  %sq0  = call float @fa2_q8_st8(<8 x float> %r0, float %invq, float %qsc, ptr addrspace(1) %x_i8, i32 %bw, i32 %blk, i32 %nblk, i32 %kb0)
  %sq1  = call float @fa2_q8_st8(<8 x float> %r1, float %invq, float %qsc, ptr addrspace(1) %x_i8, i32 %bw, i32 %blk, i32 %nblk, i32 %kb1)
  %sq2  = call float @fa2_q8_st8(<8 x float> %r2, float %invq, float %qsc, ptr addrspace(1) %x_i8, i32 %bw, i32 %blk, i32 %nblk, i32 %kb2)
  %sq3  = call float @fa2_q8_st8(<8 x float> %r3, float %invq, float %qsc, ptr addrspace(1) %x_i8, i32 %bw, i32 %blk, i32 %nblk, i32 %kb3)
  %sq4  = call float @fa2_q8_st8(<8 x float> %r4, float %invq, float %qsc, ptr addrspace(1) %x_i8, i32 %bw, i32 %blk, i32 %nblk, i32 %kb4)
  %sq5  = call float @fa2_q8_st8(<8 x float> %r5, float %invq, float %qsc, ptr addrspace(1) %x_i8, i32 %bw, i32 %blk, i32 %nblk, i32 %kb5)
  %sq6  = call float @fa2_q8_st8(<8 x float> %r6, float %invq, float %qsc, ptr addrspace(1) %x_i8, i32 %bw, i32 %blk, i32 %nblk, i32 %kb6)
  %sq7  = call float @fa2_q8_st8(<8 x float> %r7, float %invq, float %qsc, ptr addrspace(1) %x_i8, i32 %bw, i32 %blk, i32 %nblk, i32 %kb7)
  %sq01 = fadd float %sq0, %sq1
  %sq23 = fadd float %sq2, %sq3
  %sq45 = fadd float %sq4, %sq5
  %sq67 = fadd float %sq6, %sq7
  %sq03 = fadd float %sq01, %sq23
  %sq47 = fadd float %sq45, %sq67
  %sq_l = fadd float %sq03, %sq47
  %sqi  = bitcast float %sq_l to i32
  %sqs  = call i32 @llvm.amdgcn.ds.swizzle(i32 %sqi, i32 1055)
  %sqf  = bitcast i32 %sqs to float
  %sq_h = fadd float %sq_l, %sqf
  %sq_o = call float @fa2_swap16_f32(float %sq_h, i32 %p16_a)
  %btot = fadd float %sq_h, %sq_o

  %is_h0 = icmp eq i32 %half, 0
  %is_ev = icmp eq i32 %oddh, 0
  %is_wr = and i1 %is_h0, %is_ev
  br i1 %is_wr, label %wr_sc, label %exit

wr_sc:
  %xs_o = call i64 @x16_sc_off(i32 %bw, i32 %blk, i32 %nblk)
  %psc  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs_o
  store float %qsc, ptr addrspace(1) %psc, align 4
  %ps2  = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %xs_o
  store float %btot, ptr addrspace(1) %ps2, align 4
  br label %exit

exit:
  ret void
}

; 9b. glim_compact_kv_all_w32 & glim_compact_taps_w32 — Single-Dispatch Winning-Branch Compaction (< 0.04 ms!)
define amdgpu_kernel void @glim_compact_kv_all_w32(
    ptr addrspace(1) noalias readonly %kv_ptrs,
    ptr addrspace(1) noalias readonly %path_idx,
    i32 %pos0, i32 %keep, i32 %n_kv) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %bufi = udiv i32 %gid, %n_kv
  %kvh  = urem i32 %gid, %n_kv
  %ok   = icmp ult i32 %bufi, 104
  br i1 %ok, label %work, label %exit

work:
  %bi64  = zext i32 %bufi to i64
  %pp    = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %kv_ptrs, i64 %bi64
  %base  = load ptr addrspace(1), ptr addrspace(1) %pp, align 8
  %is_w  = icmp ult i32 %bufi, 78
  %nkv64 = zext i32 %n_kv to i64
  %kvh64 = zext i32 %kvh to i64
  %l4    = shl i32 %lane, 2
  %l4_64 = zext i32 %l4 to i64
  br label %kloop

kloop:
  %k     = phi i32 [ 0, %work ], [ %k_n, %kloop ]
  %k64   = zext i32 %k to i64
  %ppi   = getelementptr inbounds i32, ptr addrspace(1) %path_idx, i64 %k64
  %src_b = load i32, ptr addrspace(1) %ppi, align 4
  %ss_w  = add i32 %src_b, 2048
  %ss_g  = add i32 %pos0, %src_b
  %sslot = select i1 %is_w, i32 %ss_w, i32 %ss_g
  %dp    = add i32 %pos0, %k
  %ds_w  = and i32 %dp, 2047
  %dslot = select i1 %is_w, i32 %ds_w, i32 %dp

  %ss64  = zext i32 %sslot to i64
  %sr    = mul i64 %ss64, %nkv64
  %sh    = add i64 %sr, %kvh64
  %s128  = shl i64 %sh, 7
  %soff  = add i64 %s128, %l4_64
  %ps    = getelementptr inbounds half, ptr addrspace(1) %base, i64 %soff
  %val   = load <4 x half>, ptr addrspace(1) %ps, align 8

  %ds64  = zext i32 %dslot to i64
  %dr    = mul i64 %ds64, %nkv64
  %dh    = add i64 %dr, %kvh64
  %d128  = shl i64 %dh, 7
  %doff  = add i64 %d128, %l4_64
  %pd    = getelementptr inbounds half, ptr addrspace(1) %base, i64 %doff
  store <4 x half> %val, ptr addrspace(1) %pd, align 8

  %k_n   = add i32 %k, 1
  %more  = icmp ult i32 %k_n, %keep
  br i1 %more, label %kloop, label %exit

exit:
  ret void
}

define amdgpu_kernel void @glim_compact_taps_w32(
    ptr addrspace(1) %d_taps,
    ptr addrspace(1) noalias readonly %path_idx,
    i32 %keep, i32 %D5) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %g8   = shl i32 %gid, 8
  %i    = add i32 %g8, %tid
  %ok   = icmp ult i32 %i, %D5
  br i1 %ok, label %work, label %exit

work:
  %i64  = zext i32 %i to i64
  %D564 = zext i32 %D5 to i64
  br label %kloop

kloop:
  %k     = phi i32 [ 0, %work ], [ %k_n, %kloop ]
  %k64   = zext i32 %k to i64
  %ppi   = getelementptr inbounds i32, ptr addrspace(1) %path_idx, i64 %k64
  %src_b = load i32, ptr addrspace(1) %ppi, align 4
  %sb64  = zext i32 %src_b to i64
  %srow  = mul i64 %sb64, %D564
  %soff  = add i64 %srow, %i64
  %ps    = getelementptr inbounds float, ptr addrspace(1) %d_taps, i64 %soff
  %val   = load float, ptr addrspace(1) %ps, align 4
  %drow  = mul i64 %k64, %D564
  %doff  = add i64 %drow, %i64
  %pd    = getelementptr inbounds float, ptr addrspace(1) %d_taps, i64 %doff
  store float %val, ptr addrspace(1) %pd, align 4
  %k_n   = add i32 %k, 1
  %more  = icmp ult i32 %k_n, %keep
  br i1 %more, label %kloop, label %exit

exit:
  ret void
}

; 10. glim_swiglu_quant_w32 — Fused SwiGLU(interleaved [gate, up]) -> Q8_256 + x_sum256
define amdgpu_kernel void @glim_swiglu_quant_w32(
    ptr addrspace(1) noalias readonly %gu_buf,
    ptr addrspace(1) noalias writeonly %x_i8,
    ptr addrspace(1) noalias writeonly %x_sc,
    ptr addrspace(1) noalias writeonly %x_sum256,
    i32 %tot_blk256, i32 %nblk_ff) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok   = icmp ult i32 %gid, %tot_blk256
  br i1 %ok, label %work, label %exit

work:
  %b_i   = udiv i32 %gid, %nblk_ff
  %blk_i = urem i32 %gid, %nblk_ff
  %b64   = zext i32 %b_i to i64
  %blk64 = zext i32 %blk_i to i64
  %nff64 = zext i32 %nblk_ff to i64
  %dff64 = shl nuw i64 %nff64, 8
  %row_s = shl nuw i64 %dff64, 1
  %rb    = mul nuw i64 %b64, %row_s
  %bo    = shl nuw i64 %blk64, 8
  %l4    = shl nuw i32 %lane, 2
  %l4_64 = zext i32 %l4 to i64
  %l4B   = add nuw i32 %l4, 128
  %g_i0  = add nuw i64 %rb, %bo
  %g_iA  = add nuw i64 %g_i0, %l4_64
  %g_iB  = add nuw i64 %g_iA, 128
  %u_iA  = add nuw i64 %g_iA, %dff64
  %u_iB  = add nuw i64 %g_iB, %dff64

  %pgA   = getelementptr inbounds float, ptr addrspace(1) %gu_buf, i64 %g_iA
  %pgB   = getelementptr inbounds float, ptr addrspace(1) %gu_buf, i64 %g_iB
  %puA   = getelementptr inbounds float, ptr addrspace(1) %gu_buf, i64 %u_iA
  %puB   = getelementptr inbounds float, ptr addrspace(1) %gu_buf, i64 %u_iB
  %gvA   = load <4 x float>, ptr addrspace(1) %pgA, align 16
  %gvB   = load <4 x float>, ptr addrspace(1) %pgB, align 16
  %uvA   = load <4 x float>, ptr addrspace(1) %puA, align 16
  %uvB   = load <4 x float>, ptr addrspace(1) %puB, align 16

  %gA0 = extractelement <4 x float> %gvA, i32 0
  %gA1 = extractelement <4 x float> %gvA, i32 1
  %gA2 = extractelement <4 x float> %gvA, i32 2
  %gA3 = extractelement <4 x float> %gvA, i32 3
  %uA0 = extractelement <4 x float> %uvA, i32 0
  %uA1 = extractelement <4 x float> %uvA, i32 1
  %uA2 = extractelement <4 x float> %uvA, i32 2
  %uA3 = extractelement <4 x float> %uvA, i32 3
  %sA0 = call float @silu_f32(float %gA0)
  %sA1 = call float @silu_f32(float %gA1)
  %sA2 = call float @silu_f32(float %gA2)
  %sA3 = call float @silu_f32(float %gA3)
  %vA0 = fmul float %sA0, %uA0
  %vA1 = fmul float %sA1, %uA1
  %vA2 = fmul float %sA2, %uA2
  %vA3 = fmul float %sA3, %uA3

  %gB0 = extractelement <4 x float> %gvB, i32 0
  %gB1 = extractelement <4 x float> %gvB, i32 1
  %gB2 = extractelement <4 x float> %gvB, i32 2
  %gB3 = extractelement <4 x float> %gvB, i32 3
  %uB0 = extractelement <4 x float> %uvB, i32 0
  %uB1 = extractelement <4 x float> %uvB, i32 1
  %uB2 = extractelement <4 x float> %uvB, i32 2
  %uB3 = extractelement <4 x float> %uvB, i32 3
  %sB0 = call float @silu_f32(float %gB0)
  %sB1 = call float @silu_f32(float %gB1)
  %sB2 = call float @silu_f32(float %gB2)
  %sB3 = call float @silu_f32(float %gB3)
  %vB0 = fmul float %sB0, %uB0
  %vB1 = fmul float %sB1, %uB1
  %vB2 = fmul float %sB2, %uB2
  %vB3 = fmul float %sB3, %uB3

  %aA0  = call float @llvm.fabs.f32(float %vA0)
  %aA1  = call float @llvm.fabs.f32(float %vA1)
  %aA2  = call float @llvm.fabs.f32(float %vA2)
  %aA3  = call float @llvm.fabs.f32(float %vA3)
  %aB0  = call float @llvm.fabs.f32(float %vB0)
  %aB1  = call float @llvm.fabs.f32(float %vB1)
  %aB2  = call float @llvm.fabs.f32(float %vB2)
  %aB3  = call float @llvm.fabs.f32(float %vB3)
  %mA01 = call float @llvm.maxnum.f32(float %aA0, float %aA1)
  %mA23 = call float @llvm.maxnum.f32(float %aA2, float %aA3)
  %mB01 = call float @llvm.maxnum.f32(float %aB0, float %aB1)
  %mB23 = call float @llvm.maxnum.f32(float %aB2, float %aB3)
  %mA   = call float @llvm.maxnum.f32(float %mA01, float %mA23)
  %mB   = call float @llvm.maxnum.f32(float %mB01, float %mB23)
  %mloc = call float @llvm.maxnum.f32(float %mA, float %mB)
  %amax = call float @w32_max(float %mloc)
  %sc   = fmul float %amax, 0x3F80204080000000
  %pos  = fcmp ogt float %amax, 0.0
  %inv0 = fdiv float 127.0, %amax
  %inv  = select i1 %pos, float %inv0, float 0.0

  %qfA0 = fmul float %vA0, %inv
  %qrA0 = call float @llvm.rint.f32(float %qfA0)
  %qcA0 = call float @llvm.minnum.f32(float %qrA0, float 127.0)
  %qdA0 = call float @llvm.maxnum.f32(float %qcA0, float -127.0)
  %qiA0 = fptosi float %qdA0 to i32
  %qfA1 = fmul float %vA1, %inv
  %qrA1 = call float @llvm.rint.f32(float %qfA1)
  %qcA1 = call float @llvm.minnum.f32(float %qrA1, float 127.0)
  %qdA1 = call float @llvm.maxnum.f32(float %qcA1, float -127.0)
  %qiA1 = fptosi float %qdA1 to i32
  %qfA2 = fmul float %vA2, %inv
  %qrA2 = call float @llvm.rint.f32(float %qfA2)
  %qcA2 = call float @llvm.minnum.f32(float %qrA2, float 127.0)
  %qdA2 = call float @llvm.maxnum.f32(float %qcA2, float -127.0)
  %qiA2 = fptosi float %qdA2 to i32
  %qfA3 = fmul float %vA3, %inv
  %qrA3 = call float @llvm.rint.f32(float %qfA3)
  %qcA3 = call float @llvm.minnum.f32(float %qrA3, float 127.0)
  %qdA3 = call float @llvm.maxnum.f32(float %qcA3, float -127.0)
  %qiA3 = fptosi float %qdA3 to i32

  %qfB0 = fmul float %vB0, %inv
  %qrB0 = call float @llvm.rint.f32(float %qfB0)
  %qcB0 = call float @llvm.minnum.f32(float %qrB0, float 127.0)
  %qdB0 = call float @llvm.maxnum.f32(float %qcB0, float -127.0)
  %qiB0 = fptosi float %qdB0 to i32
  %qfB1 = fmul float %vB1, %inv
  %qrB1 = call float @llvm.rint.f32(float %qfB1)
  %qcB1 = call float @llvm.minnum.f32(float %qrB1, float 127.0)
  %qdB1 = call float @llvm.maxnum.f32(float %qcB1, float -127.0)
  %qiB1 = fptosi float %qdB1 to i32
  %qfB2 = fmul float %vB2, %inv
  %qrB2 = call float @llvm.rint.f32(float %qfB2)
  %qcB2 = call float @llvm.minnum.f32(float %qrB2, float 127.0)
  %qdB2 = call float @llvm.maxnum.f32(float %qcB2, float -127.0)
  %qiB2 = fptosi float %qdB2 to i32
  %qfB3 = fmul float %vB3, %inv
  %qrB3 = call float @llvm.rint.f32(float %qfB3)
  %qcB3 = call float @llvm.minnum.f32(float %qrB3, float 127.0)
  %qdB3 = call float @llvm.maxnum.f32(float %qcB3, float -127.0)
  %qiB3 = fptosi float %qdB3 to i32

  %bA0m  = and i32 %qiA0, 255
  %bA1m  = and i32 %qiA1, 255
  %bA2m  = and i32 %qiA2, 255
  %bA3m  = and i32 %qiA3, 255
  %bA1s  = shl i32 %bA1m, 8
  %bA2s  = shl i32 %bA2m, 16
  %bA3s  = shl i32 %bA3m, 24
  %pA01  = or i32 %bA0m, %bA1s
  %pA23  = or i32 %bA2s, %bA3s
  %packA = or i32 %pA01, %pA23
  %xiA_o = call i64 @x16_i8_off(i32 %b_i, i32 %blk_i, i32 %nblk_ff, i32 %l4)
  %pi8A  = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %xiA_o
  store i32 %packA, ptr addrspace(1) %pi8A, align 4

  %bB0m  = and i32 %qiB0, 255
  %bB1m  = and i32 %qiB1, 255
  %bB2m  = and i32 %qiB2, 255
  %bB3m  = and i32 %qiB3, 255
  %bB1s  = shl i32 %bB1m, 8
  %bB2s  = shl i32 %bB2m, 16
  %bB3s  = shl i32 %bB3m, 24
  %pB01  = or i32 %bB0m, %bB1s
  %pB23  = or i32 %bB2s, %bB3s
  %packB = or i32 %pB01, %pB23
  %xiB_o = call i64 @x16_i8_off(i32 %b_i, i32 %blk_i, i32 %nblk_ff, i32 %l4B)
  %pi8B  = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %xiB_o
  store i32 %packB, ptr addrspace(1) %pi8B, align 4

  %sA0f = sitofp i32 %qiA0 to float
  %sA1f = sitofp i32 %qiA1 to float
  %sA2f = sitofp i32 %qiA2 to float
  %sA3f = sitofp i32 %qiA3 to float
  %vA0q = fmul float %sA0f, %sc
  %vA1q = fmul float %sA1f, %sc
  %vA2q = fmul float %sA2f, %sc
  %vA3q = fmul float %sA3f, %sc
  %a01q = fadd float %vA0q, %vA1q
  %a23q = fadd float %vA2q, %vA3q
  %a4q  = fadd float %a01q, %a23q
  %sumA = call float @w32_sum(float %a4q)

  %sB0f = sitofp i32 %qiB0 to float
  %sB1f = sitofp i32 %qiB1 to float
  %sB2f = sitofp i32 %qiB2 to float
  %sB3f = sitofp i32 %qiB3 to float
  %vB0q = fmul float %sB0f, %sc
  %vB1q = fmul float %sB1f, %sc
  %vB2q = fmul float %sB2f, %sc
  %vB3q = fmul float %sB3f, %sc
  %b01q = fadd float %vB0q, %vB1q
  %b23q = fadd float %vB2q, %vB3q
  %b4q  = fadd float %b01q, %b23q
  %sumB = call float @w32_sum(float %b4q)

  %tot  = fadd float %sumA, %sumB
  %is0  = icmp eq i32 %lane, 0
  br i1 %is0, label %st_sum, label %exit

st_sum:
  %xs_o = call i64 @x16_sc_off(i32 %b_i, i32 %blk_i, i32 %nblk_ff)
  %psc  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs_o
  store float %sc, ptr addrspace(1) %psc, align 4
  %ps2  = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %xs_o
  store float %tot, ptr addrspace(1) %ps2, align 4
  br label %exit

exit:
  ret void
}

; 11. glim_logit_softcap_argmax_w32
define amdgpu_kernel void @glim_logit_softcap_argmax_w32(
    ptr addrspace(1) %logits,
    ptr addrspace(1) %out_val,
    ptr addrspace(1) %out_idx,
    i32 %V, i32 %B, float %lscale, float %softcap, i32 %vocab_offset, i32 %do_write) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %b   = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok  = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %exit

work:
  %wave    = lshr i32 %tid, 5
  %lane    = and i32 %tid, 31
  %b64     = zext i32 %b to i64
  %V64     = zext i32 %V to i64
  %boff    = mul i64 %b64, %V64
  %pl      = getelementptr inbounds float, ptr addrspace(1) %logits, i64 %boff
  %has_cap = fcmp ogt float %softcap, 0.0
  %ic0     = fdiv float 1.0, %softcap
  %inv_cap = select i1 %has_cap, float %ic0, float 0.0
  %dw      = icmp ne i32 %do_write, 0
  br label %scan

scan:
  %i   = phi i32 [ %tid, %work ], [ %i_n, %scan_next ]
  %bv  = phi float [ -1.0e30, %work ], [ %bv_n, %scan_next ]
  %bi  = phi i32 [ 0, %work ], [ %bi_n, %scan_next ]
  %inb = icmp ult i32 %i, %V
  br i1 %inb, label %scan_body, label %wred

scan_body:
  %i64 = zext i32 %i to i64
  %p   = getelementptr inbounds float, ptr addrspace(1) %pl, i64 %i64
  %raw = load float, ptr addrspace(1) %p, align 4
  %s1  = fmul float %raw, %lscale
  br i1 %has_cap, label %do_cap, label %no_cap

do_cap:
  %sc_in = fmul float %s1, %inv_cap
  %tc    = call float @tanh_f32(float %sc_in)
  %v_c   = fmul float %tc, %softcap
  br label %got_v

no_cap:
  br label %got_v

got_v:
  %val = phi float [ %v_c, %do_cap ], [ %s1, %no_cap ]
  br i1 %dw, label %wr_v, label %cmp_v

wr_v:
  store float %val, ptr addrspace(1) %p, align 4
  br label %cmp_v

cmp_v:
  %gt   = fcmp ogt float %val, %bv
  %bv_n = select i1 %gt, float %val, float %bv
  %bi_n = select i1 %gt, i32 %i, i32 %bi
  br label %scan_next

scan_next:
  %i_n = add i32 %i, 256
  br label %scan

wred:
  %wm   = call float @w32_max(float %bv)
  %is_w = fcmp oeq float %bv, %wm
  %cand = select i1 %is_w, i32 %bi, i32 2147483647
  %c16  = call i32 @w32_umin(i32 %cand)
  %is0  = icmp eq i32 %lane, 0
  br i1 %is0, label %st_w, label %syn

st_w:
  %w64 = zext i32 %wave to i64
  %pv  = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v, i64 0, i64 %w64
  %pi  = getelementptr inbounds [8 x i32],   ptr addrspace(3) @lds_am_i, i64 0, i64 %w64
  store float %wm,  ptr addrspace(3) %pv, align 4
  store i32   %c16, ptr addrspace(3) %pi, align 4
  br label %syn

syn:
  call void @wg_barrier()
  %is_t0 = icmp eq i32 %tid, 0
  br i1 %is_t0, label %floop, label %exit

floop:
  %w   = phi i32 [ 0, %syn ], [ %w_n, %floop ]
  %fv  = phi float [ -1.0e30, %syn ], [ %fv_n, %floop ]
  %fi  = phi i32 [ 2147483647, %syn ], [ %fi_n, %floop ]
  %wi  = zext i32 %w to i64
  %pvv = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v, i64 0, i64 %wi
  %pii = getelementptr inbounds [8 x i32],   ptr addrspace(3) @lds_am_i, i64 0, i64 %wi
  %vv  = load float, ptr addrspace(3) %pvv, align 4
  %ii  = load i32,   ptr addrspace(3) %pii, align 4
  %gtf = fcmp ogt float %vv, %fv
  %eqf = fcmp oeq float %vv, %fv
  %lti = icmp ult i32 %ii, %fi
  %tie = and i1 %eqf, %lti
  %win = or i1 %gtf, %tie
  %fv_n = select i1 %win, float %vv, float %fv
  %fi_n = select i1 %win, i32 %ii, i32 %fi
  %w_n  = add i32 %w, 1
  %mw   = icmp ult i32 %w_n, 8
  br i1 %mw, label %floop, label %st_fin

st_fin:
  %pov = getelementptr inbounds float, ptr addrspace(1) %out_val, i64 %b64
  %poi = getelementptr inbounds i32,   ptr addrspace(1) %out_idx, i64 %b64
  store float %fv_n, ptr addrspace(1) %pov, align 4
  %gid_out = add i32 %fi_n, %vocab_offset
  store i32 %gid_out, ptr addrspace(1) %poi, align 4
  br label %exit

exit:
  ret void
}

; 11b. glim_lmhead_argmax_wmma16_w32 & glim_lmhead_argmax_s2_w32 — Fused LM-Head Argmax (ZERO d_logits DRAM R/W!)
define internal void @w16_argmax_st(
    float %v_in, i32 %i_in, i32 %slot_lds, i32 %col) alwaysinline {
entry:
  %v0i = bitcast float %v_in to i32
  %s1v = call i32 @llvm.amdgcn.ds.swizzle(i32 %v0i, i32 1055)
  %s1i = call i32 @llvm.amdgcn.ds.swizzle(i32 %i_in, i32 1055)
  %f1v = bitcast i32 %s1v to float
  %g1  = fcmp ogt float %f1v, %v_in
  %e1  = fcmp oeq float %f1v, %v_in
  %l1  = icmp ult i32 %s1i, %i_in
  %t1  = and i1 %e1, %l1
  %w1  = or i1 %g1, %t1
  %v1  = select i1 %w1, float %f1v, float %v_in
  %i1  = select i1 %w1, i32 %s1i, i32 %i_in

  %v1i = bitcast float %v1 to i32
  %s2v = call i32 @llvm.amdgcn.ds.swizzle(i32 %v1i, i32 2079)
  %s2i = call i32 @llvm.amdgcn.ds.swizzle(i32 %i1, i32 2079)
  %f2v = bitcast i32 %s2v to float
  %g2  = fcmp ogt float %f2v, %v1
  %e2  = fcmp oeq float %f2v, %v1
  %l2  = icmp ult i32 %s2i, %i1
  %t2  = and i1 %e2, %l2
  %w2  = or i1 %g2, %t2
  %v2  = select i1 %w2, float %f2v, float %v1
  %i2  = select i1 %w2, i32 %s2i, i32 %i1

  %v2i = bitcast float %v2 to i32
  %s4v = call i32 @llvm.amdgcn.ds.swizzle(i32 %v2i, i32 4127)
  %s4i = call i32 @llvm.amdgcn.ds.swizzle(i32 %i2, i32 4127)
  %f4v = bitcast i32 %s4v to float
  %g4  = fcmp ogt float %f4v, %v2
  %e4  = fcmp oeq float %f4v, %v2
  %l4  = icmp ult i32 %s4i, %i2
  %t4  = and i1 %e4, %l4
  %w4  = or i1 %g4, %t4
  %v4  = select i1 %w4, float %f4v, float %v2
  %i4  = select i1 %w4, i32 %s4i, i32 %i2

  %v4i = bitcast float %v4 to i32
  %s8v = call i32 @llvm.amdgcn.ds.swizzle(i32 %v4i, i32 8223)
  %s8i = call i32 @llvm.amdgcn.ds.swizzle(i32 %i4, i32 8223)
  %f8v = bitcast i32 %s8v to float
  %g8  = fcmp ogt float %f8v, %v4
  %e8  = fcmp oeq float %f8v, %v4
  %l8  = icmp ult i32 %s8i, %i4
  %t8  = and i1 %e8, %l8
  %w8  = or i1 %g8, %t8
  %v8  = select i1 %w8, float %f8v, float %v4
  %i8  = select i1 %w8, i32 %s8i, i32 %i4

  %is0 = icmp eq i32 %col, 0
  br i1 %is0, label %st, label %done
st:
  %sl64 = zext i32 %slot_lds to i64
  %pv   = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_lm_v, i64 0, i64 %sl64
  %pi   = getelementptr inbounds [64 x i32],   ptr addrspace(3) @lds_lm_i, i64 0, i64 %sl64
  store float %v8, ptr addrspace(3) %pv, align 4
  store i32   %i8, ptr addrspace(3) %pi, align 4
  br label %done
done:
  ret void
}

define amdgpu_kernel void @glim_lmhead_argmax_wmma16_w32(
    ptr addrspace(1) noalias readonly %w_nib,
    ptr addrspace(1) noalias readonly %w_scmn,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %x_sum256,
    ptr addrspace(1) noalias writeonly %out_v,
    ptr addrspace(1) noalias writeonly %out_i,
    i32 %N, i32 %K, i32 %M) #6 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %col   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4

  %Nt64  = add i32 %N, 63
  %n_wgx = lshr i32 %Nt64, 6
  %btile = udiv i32 %gid, %n_wgx
  %n_wg  = urem i32 %gid, %n_wgx
  %mbase = shl i32 %btile, 4
  %nwg64 = shl i32 %n_wg, 6
  %w16   = shl i32 %wave, 4
  %nbase = add i32 %nwg64, %w16

  %nblk   = lshr i32 %K, 8
  %nblk64 = zext i32 %nblk to i64
  %K64    = zext i32 %K to i64
  %hK64   = lshr i64 %K64, 1

  %Nm1    = sub i32 %N, 1
  %n_raw  = add i32 %nbase, %col
  %n_ok   = icmp ult i32 %n_raw, %N
  %nt_raw = lshr i32 %nbase, 4
  %nt_max = lshr i32 %Nm1, 4
  %ntile  = select i1 %n_ok, i32 %nt_raw, i32 %nt_max
  %nt64   = zext i32 %ntile to i64
  %col64  = zext i32 %col to i64
  %col16  = shl i64 %col64, 4
  %nt_nb  = mul i64 %nt64, %nblk64
  %nt_b   = shl i64 %nt_nb, 11
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %w_nib, i64 %nt_b
  %w_row  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %col16
  %nt_s   = shl i64 %nt_nb, 4
  %s_base = getelementptr inbounds <2 x half>, ptr addrspace(1) %w_scmn, i64 %nt_s
  %s_row  = getelementptr inbounds <2 x half>, ptr addrspace(1) %s_base, i64 %col64

  %Mm1    = sub i32 %M, 1
  %m0_raw = add i32 %mbase, %col
  %m0_lt  = icmp ult i32 %m0_raw, %M
  %m0_cl  = select i1 %m0_lt, i32 %m0_raw, i32 %Mm1
  %m0_tb  = lshr i32 %m0_cl, 4
  %m0_ml  = and i32 %m0_cl, 15
  %m0_t64 = zext i32 %m0_tb to i64
  %m0_l64 = zext i32 %m0_ml to i64
  %m0_tnb = mul i64 %m0_t64, %nblk64
  %m0_x0  = shl i64 %m0_tnb, 12
  %m0_l16 = shl i64 %m0_l64, 4
  %x0_off = add i64 %m0_x0, %m0_l16
  %x_row0 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x0_off
  %m0_s0  = shl i64 %m0_tnb, 4
  %xs_off = add i64 %m0_s0, %m0_l64
  %xs_r0  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs_off
  %xu_r0  = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %xs_off
  %bp_b   = shl i32 %half, 2
  br label %blk_loop

blk_loop:
  %blk  = phi i32 [ 0, %entry ], [ %blk_n, %blk_done ]
  %acc0 = phi <8 x float> [ zeroinitializer, %entry ], [ %acc0_m, %blk_done ]
  %cblk = icmp ult i32 %blk, %nblk
  br i1 %cblk, label %blk_body, label %reduce_out

blk_body:
  %blk64 = zext i32 %blk to i64
  %boff  = shl i64 %blk64, 11
  %pw    = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  %k_b0  = shl i64 %blk64, 12
  br label %g_loop

g_loop:
  %g     = phi i32 [ 0, %blk_body ], [ %g_n, %g_loop ]
  %ia0   = phi <8 x i32> [ zeroinitializer, %blk_body ], [ %aq_hi, %g_loop ]
  %g64   = zext i32 %g to i64
  %g512  = shl i64 %g64, 9
  %pqs0  = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 %g512
  %pqs1  = getelementptr inbounds i8, ptr addrspace(1) %pqs0, i64 256
  %qs0   = load <4 x i32>, ptr addrspace(1) %pqs0, align 16
  %qs1   = load <4 x i32>, ptr addrspace(1) %pqs1, align 16

  %wlo0  = and <4 x i32> %qs0, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %wlo1  = and <4 x i32> %qs1, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %g1024 = shl i64 %g64, 10
  %k_lo  = add i64 %k_b0, %g1024
  %px0a  = getelementptr inbounds i8, ptr addrspace(1) %x_row0, i64 %k_lo
  %px0b  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 256
  %xa0a  = load <4 x i32>, ptr addrspace(1) %px0a, align 16
  %xa0b  = load <4 x i32>, ptr addrspace(1) %px0b, align 16
  %aq_l0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0a, i1 false, <4 x i32> %wlo0, <8 x i32> %ia0, i1 false)
  %aq_lo = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0b, i1 false, <4 x i32> %wlo1, <8 x i32> %aq_l0, i1 false)

  %qs0h  = lshr <4 x i32> %qs0, <i32 4, i32 4, i32 4, i32 4>
  %qs1h  = lshr <4 x i32> %qs1, <i32 4, i32 4, i32 4, i32 4>
  %whi0  = and <4 x i32> %qs0h, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %whi1  = and <4 x i32> %qs1h, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %px0c  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 512
  %px0d  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 768
  %xa0c  = load <4 x i32>, ptr addrspace(1) %px0c, align 16
  %xa0d  = load <4 x i32>, ptr addrspace(1) %px0d, align 16
  %aq_h0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0c, i1 false, <4 x i32> %whi0, <8 x i32> %aq_lo, i1 false)
  %aq_hi = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0d, i1 false, <4 x i32> %whi1, <8 x i32> %aq_h0, i1 false)

  %g_n   = add i32 %g, 1
  %cg    = icmp ult i32 %g_n, 4
  br i1 %cg, label %g_loop, label %blk_done

blk_done:
  %bs16   = shl i64 %blk64, 4
  %psm    = getelementptr inbounds <2 x half>, ptr addrspace(1) %s_row, i64 %bs16
  %smh    = load <2 x half>, ptr addrspace(1) %psm, align 4
  %sm     = fpext <2 x half> %smh to <2 x float>
  %sc     = extractelement <2 x float> %sm, i32 0
  %mn     = extractelement <2 x float> %sm, i32 1
  %pxs    = getelementptr inbounds float, ptr addrspace(1) %xs_r0, i64 %bs16
  %xsf    = load float, ptr addrspace(1) %pxs, align 4
  %xsi    = bitcast float %xsf to i32
  %acc0_q = call <8 x float> @wmma_acc8_bp(<8 x float> %acc0, <8 x i32> %aq_hi, float %sc, i32 %xsi, i32 %bp_b)
  %pxu    = getelementptr inbounds float, ptr addrspace(1) %xu_r0, i64 %bs16
  %xuf    = load float, ptr addrspace(1) %pxu, align 4
  %xui    = bitcast float %xuf to i32
  %acc0_m = call <8 x float> @wmma_add_mn8_bp(<8 x float> %acc0_q, float %mn, i32 %xui, i32 %bp_b)
  %blk_n  = add i32 %blk, 1
  br label %blk_loop

reduce_out:
  %half_r = lshr i32 %bp_b, 2
  %wb_lds = shl i32 %wave, 4
  %sb0 = add i32 %wb_lds, %half_r
  %e0r = extractelement <8 x float> %acc0, i32 0
  %e0  = select i1 %n_ok, float %e0r, float -1.0e30
  call void @w16_argmax_st(float %e0, i32 %n_raw, i32 %sb0, i32 %col)

  %sb1 = add i32 %sb0, 2
  %e1r = extractelement <8 x float> %acc0, i32 1
  %e1  = select i1 %n_ok, float %e1r, float -1.0e30
  call void @w16_argmax_st(float %e1, i32 %n_raw, i32 %sb1, i32 %col)

  %sb2 = add i32 %sb0, 4
  %e2r = extractelement <8 x float> %acc0, i32 2
  %e2  = select i1 %n_ok, float %e2r, float -1.0e30
  call void @w16_argmax_st(float %e2, i32 %n_raw, i32 %sb2, i32 %col)

  %sb3 = add i32 %sb0, 6
  %e3r = extractelement <8 x float> %acc0, i32 3
  %e3  = select i1 %n_ok, float %e3r, float -1.0e30
  call void @w16_argmax_st(float %e3, i32 %n_raw, i32 %sb3, i32 %col)

  %sb4 = add i32 %sb0, 8
  %e4r = extractelement <8 x float> %acc0, i32 4
  %e4  = select i1 %n_ok, float %e4r, float -1.0e30
  call void @w16_argmax_st(float %e4, i32 %n_raw, i32 %sb4, i32 %col)

  %sb5 = add i32 %sb0, 10
  %e5r = extractelement <8 x float> %acc0, i32 5
  %e5  = select i1 %n_ok, float %e5r, float -1.0e30
  call void @w16_argmax_st(float %e5, i32 %n_raw, i32 %sb5, i32 %col)

  %sb6 = add i32 %sb0, 12
  %e6r = extractelement <8 x float> %acc0, i32 6
  %e6  = select i1 %n_ok, float %e6r, float -1.0e30
  call void @w16_argmax_st(float %e6, i32 %n_raw, i32 %sb6, i32 %col)

  %sb7 = add i32 %sb0, 14
  %e7r = extractelement <8 x float> %acc0, i32 7
  %e7  = select i1 %n_ok, float %e7r, float -1.0e30
  call void @w16_argmax_st(float %e7, i32 %n_raw, i32 %sb7, i32 %col)

  call void @wg_barrier()
  %is_m = icmp ult i32 %tid, 16
  br i1 %is_m, label %chk_m, label %exit

chk_m:
  %m_id = add i32 %mbase, %tid
  %m_ok = icmp ult i32 %m_id, %M
  br i1 %m_ok, label %wg_red, label %exit

wg_red:
  %t64  = zext i32 %tid to i64
  %p0v  = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_lm_v, i64 0, i64 %t64
  %p0i  = getelementptr inbounds [64 x i32],   ptr addrspace(3) @lds_lm_i, i64 0, i64 %t64
  %bv0  = load float, ptr addrspace(3) %p0v, align 4
  %bi0  = load i32,   ptr addrspace(3) %p0i, align 4

  %o1   = add i64 %t64, 16
  %p1v  = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_lm_v, i64 0, i64 %o1
  %p1i  = getelementptr inbounds [64 x i32],   ptr addrspace(3) @lds_lm_i, i64 0, i64 %o1
  %cv1  = load float, ptr addrspace(3) %p1v, align 4
  %ci1  = load i32,   ptr addrspace(3) %p1i, align 4
  %gt1  = fcmp ogt float %cv1, %bv0
  %eq1  = fcmp oeq float %cv1, %bv0
  %lt1  = icmp ult i32 %ci1, %bi0
  %ti1  = and i1 %eq1, %lt1
  %wn1  = or i1 %gt1, %ti1
  %bv1  = select i1 %wn1, float %cv1, float %bv0
  %bi1  = select i1 %wn1, i32 %ci1, i32 %bi0

  %o2   = add i64 %t64, 32
  %p2v  = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_lm_v, i64 0, i64 %o2
  %p2i  = getelementptr inbounds [64 x i32],   ptr addrspace(3) @lds_lm_i, i64 0, i64 %o2
  %cv2  = load float, ptr addrspace(3) %p2v, align 4
  %ci2  = load i32,   ptr addrspace(3) %p2i, align 4
  %gt2  = fcmp ogt float %cv2, %bv1
  %eq2  = fcmp oeq float %cv2, %bv1
  %lt2  = icmp ult i32 %ci2, %bi1
  %ti2  = and i1 %eq2, %lt2
  %wn2  = or i1 %gt2, %ti2
  %bv2  = select i1 %wn2, float %cv2, float %bv1
  %bi2  = select i1 %wn2, i32 %ci2, i32 %bi1

  %o3   = add i64 %t64, 48
  %p3v  = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_lm_v, i64 0, i64 %o3
  %p3i  = getelementptr inbounds [64 x i32],   ptr addrspace(3) @lds_lm_i, i64 0, i64 %o3
  %cv3  = load float, ptr addrspace(3) %p3v, align 4
  %ci3  = load i32,   ptr addrspace(3) %p3i, align 4
  %gt3  = fcmp ogt float %cv3, %bv2
  %eq3  = fcmp oeq float %cv3, %bv2
  %lt3  = icmp ult i32 %ci3, %bi2
  %ti3  = and i1 %eq3, %lt3
  %wn3  = or i1 %gt3, %ti3
  %bv3  = select i1 %wn3, float %cv3, float %bv2
  %bi3  = select i1 %wn3, i32 %ci3, i32 %bi2

  %m64  = zext i32 %m_id to i64
  %nw64 = zext i32 %n_wgx to i64
  %ng64 = zext i32 %n_wg to i64
  %moff = mul i64 %m64, %nw64
  %ooff = add i64 %moff, %ng64
  %pov  = getelementptr inbounds float, ptr addrspace(1) %out_v, i64 %ooff
  %poi  = getelementptr inbounds i32,   ptr addrspace(1) %out_i, i64 %ooff
  store float %bv3, ptr addrspace(1) %pov, align 4
  store i32   %bi3, ptr addrspace(1) %poi, align 4
  br label %exit

exit:
  ret void
}

define amdgpu_kernel void @glim_lmhead_argmax_s2_w32(
    ptr addrspace(1) noalias readonly %in_v,
    ptr addrspace(1) noalias readonly %in_i,
    ptr addrspace(1) noalias writeonly %out_val,
    ptr addrspace(1) noalias writeonly %out_idx,
    i32 %N_wg, i32 %B, i32 %vocab_offset) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %b   = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok  = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %exit

work:
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %b64  = zext i32 %b to i64
  %N64  = zext i32 %N_wg to i64
  %boff = mul i64 %b64, %N64
  %pv_b = getelementptr inbounds float, ptr addrspace(1) %in_v, i64 %boff
  %pi_b = getelementptr inbounds i32,   ptr addrspace(1) %in_i, i64 %boff
  br label %scan

scan:
  %i   = phi i32   [ %tid, %work ], [ %i_n, %scan_next ]
  %bv  = phi float [ -1.0e30, %work ], [ %bv_n, %scan_next ]
  %bi  = phi i32   [ 2147483647, %work ], [ %bi_n, %scan_next ]
  %inb = icmp ult i32 %i, %N_wg
  br i1 %inb, label %scan_body, label %wred

scan_body:
  %i64 = zext i32 %i to i64
  %pv  = getelementptr inbounds float, ptr addrspace(1) %pv_b, i64 %i64
  %pi  = getelementptr inbounds i32,   ptr addrspace(1) %pi_b, i64 %i64
  %cv  = load float, ptr addrspace(1) %pv, align 4
  %ci  = load i32,   ptr addrspace(1) %pi, align 4
  %gt  = fcmp ogt float %cv, %bv
  %eq  = fcmp oeq float %cv, %bv
  %lt  = icmp ult i32 %ci, %bi
  %ti  = and i1 %eq, %lt
  %wn  = or i1 %gt, %ti
  %bv_n = select i1 %wn, float %cv, float %bv
  %bi_n = select i1 %wn, i32 %ci, i32 %bi
  br label %scan_next

scan_next:
  %i_n = add i32 %i, 256
  br label %scan

wred:
  %wm   = call float @w32_max(float %bv)
  %is_w = fcmp oeq float %bv, %wm
  %cand = select i1 %is_w, i32 %bi, i32 2147483647
  %c16  = call i32 @w32_umin(i32 %cand)
  %is0  = icmp eq i32 %lane, 0
  br i1 %is0, label %st_w, label %syn

st_w:
  %w64 = zext i32 %wave to i64
  %plv = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v, i64 0, i64 %w64
  %pli = getelementptr inbounds [8 x i32],   ptr addrspace(3) @lds_am_i, i64 0, i64 %w64
  store float %wm,  ptr addrspace(3) %plv, align 4
  store i32   %c16, ptr addrspace(3) %pli, align 4
  br label %syn

syn:
  call void @wg_barrier()
  %is_t0 = icmp eq i32 %tid, 0
  br i1 %is_t0, label %floop, label %exit

floop:
  %w   = phi i32   [ 0, %syn ], [ %w_n, %floop ]
  %fv  = phi float [ -1.0e30, %syn ], [ %fv_n, %floop ]
  %fi  = phi i32   [ 2147483647, %syn ], [ %fi_n, %floop ]
  %wi  = zext i32 %w to i64
  %pvv = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v, i64 0, i64 %wi
  %pii = getelementptr inbounds [8 x i32],   ptr addrspace(3) @lds_am_i, i64 0, i64 %wi
  %vv  = load float, ptr addrspace(3) %pvv, align 4
  %ii  = load i32,   ptr addrspace(3) %pii, align 4
  %gtf = fcmp ogt float %vv, %fv
  %eqf = fcmp oeq float %vv, %fv
  %lti = icmp ult i32 %ii, %fi
  %tie = and i1 %eqf, %lti
  %win = or i1 %gtf, %tie
  %fv_n = select i1 %win, float %vv, float %fv
  %fi_n = select i1 %win, i32 %ii, i32 %fi
  %w_n  = add i32 %w, 1
  %mw   = icmp ult i32 %w_n, 8
  br i1 %mw, label %floop, label %st_fin

st_fin:
  %pov = getelementptr inbounds float, ptr addrspace(1) %out_val, i64 %b64
  %poi = getelementptr inbounds i32,   ptr addrspace(1) %out_idx, i64 %b64
  store float %fv_n, ptr addrspace(1) %pov, align 4
  %gid_out = add i32 %fi_n, %vocab_offset
  store i32 %gid_out, ptr addrspace(1) %poi, align 4
  br label %exit

exit:
  ret void
}

; 11c. glim_lmhead_argmax_wmma32_w32 — Single-Weight-Read 32-Token Fused LM-Head Argmax (saves 3.5 ms on B=17..32!)
define internal void @wg_lm_red_st(
    ptr addrspace(1) %out_v, ptr addrspace(1) %out_i, i32 %tid, i32 %mbase, i32 %M, i32 %n_wgx, i32 %n_wg) alwaysinline {
entry:
  %is_m = icmp ult i32 %tid, 16
  br i1 %is_m, label %chk_m, label %done
chk_m:
  %m_id = add i32 %mbase, %tid
  %m_ok = icmp ult i32 %m_id, %M
  br i1 %m_ok, label %wg_red, label %done
wg_red:
  %t64  = zext i32 %tid to i64
  %p0v  = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_lm_v, i64 0, i64 %t64
  %p0i  = getelementptr inbounds [64 x i32],   ptr addrspace(3) @lds_lm_i, i64 0, i64 %t64
  %bv0  = load float, ptr addrspace(3) %p0v, align 4
  %bi0  = load i32,   ptr addrspace(3) %p0i, align 4

  %o1   = add i64 %t64, 16
  %p1v  = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_lm_v, i64 0, i64 %o1
  %p1i  = getelementptr inbounds [64 x i32],   ptr addrspace(3) @lds_lm_i, i64 0, i64 %o1
  %cv1  = load float, ptr addrspace(3) %p1v, align 4
  %ci1  = load i32,   ptr addrspace(3) %p1i, align 4
  %gt1  = fcmp ogt float %cv1, %bv0
  %eq1  = fcmp oeq float %cv1, %bv0
  %lt1  = icmp ult i32 %ci1, %bi0
  %ti1  = and i1 %eq1, %lt1
  %wn1  = or i1 %gt1, %ti1
  %bv1  = select i1 %wn1, float %cv1, float %bv0
  %bi1  = select i1 %wn1, i32 %ci1, i32 %bi0

  %o2   = add i64 %t64, 32
  %p2v  = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_lm_v, i64 0, i64 %o2
  %p2i  = getelementptr inbounds [64 x i32],   ptr addrspace(3) @lds_lm_i, i64 0, i64 %o2
  %cv2  = load float, ptr addrspace(3) %p2v, align 4
  %ci2  = load i32,   ptr addrspace(3) %p2i, align 4
  %gt2  = fcmp ogt float %cv2, %bv1
  %eq2  = fcmp oeq float %cv2, %bv1
  %lt2  = icmp ult i32 %ci2, %bi1
  %ti2  = and i1 %eq2, %lt2
  %wn2  = or i1 %gt2, %ti2
  %bv2  = select i1 %wn2, float %cv2, float %bv1
  %bi2  = select i1 %wn2, i32 %ci2, i32 %bi1

  %o3   = add i64 %t64, 48
  %p3v  = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_lm_v, i64 0, i64 %o3
  %p3i  = getelementptr inbounds [64 x i32],   ptr addrspace(3) @lds_lm_i, i64 0, i64 %o3
  %cv3  = load float, ptr addrspace(3) %p3v, align 4
  %ci3  = load i32,   ptr addrspace(3) %p3i, align 4
  %gt3  = fcmp ogt float %cv3, %bv2
  %eq3  = fcmp oeq float %cv3, %bv2
  %lt3  = icmp ult i32 %ci3, %bi2
  %ti3  = and i1 %eq3, %lt3
  %wn3  = or i1 %gt3, %ti3
  %bv3  = select i1 %wn3, float %cv3, float %bv2
  %bi3  = select i1 %wn3, i32 %ci3, i32 %bi2

  %m64  = zext i32 %m_id to i64
  %nw64 = zext i32 %n_wgx to i64
  %ng64 = zext i32 %n_wg to i64
  %moff = mul i64 %m64, %nw64
  %ooff = add i64 %moff, %ng64
  %pov  = getelementptr inbounds float, ptr addrspace(1) %out_v, i64 %ooff
  %poi  = getelementptr inbounds i32,   ptr addrspace(1) %out_i, i64 %ooff
  store float %bv3, ptr addrspace(1) %pov, align 4
  store i32   %bi3, ptr addrspace(1) %poi, align 4
  br label %done
done:
  ret void
}

define amdgpu_kernel void @glim_lmhead_argmax_wmma32_w32(
    ptr addrspace(1) noalias readonly %w_nib,
    ptr addrspace(1) noalias readonly %w_scmn,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %x_sum256,
    ptr addrspace(1) noalias writeonly %out_v,
    ptr addrspace(1) noalias writeonly %out_i,
    i32 %N, i32 %K, i32 %M) #4 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %col   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4

  %Nt64  = add i32 %N, 63
  %n_wgx = lshr i32 %Nt64, 6
  %btile = udiv i32 %gid, %n_wgx
  %n_wg  = urem i32 %gid, %n_wgx
  %mbase = shl i32 %btile, 5
  %nwg64 = shl i32 %n_wg, 6
  %w16   = shl i32 %wave, 4
  %nbase = add i32 %nwg64, %w16

  %nblk   = lshr i32 %K, 8
  %nblk64 = zext i32 %nblk to i64
  %K64    = zext i32 %K to i64
  %hK64   = lshr i64 %K64, 1

  %Nm1    = sub i32 %N, 1
  %n_raw  = add i32 %nbase, %col
  %n_ok   = icmp ult i32 %n_raw, %N
  %nt_raw = lshr i32 %nbase, 4
  %nt_max = lshr i32 %Nm1, 4
  %ntile  = select i1 %n_ok, i32 %nt_raw, i32 %nt_max
  %nt64   = zext i32 %ntile to i64
  %col64  = zext i32 %col to i64
  %col16  = shl i64 %col64, 4
  %nt_nb  = mul i64 %nt64, %nblk64
  %nt_b   = shl i64 %nt_nb, 11
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %w_nib, i64 %nt_b
  %w_row  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %col16
  %nt_s   = shl i64 %nt_nb, 4
  %s_base = getelementptr inbounds <2 x half>, ptr addrspace(1) %w_scmn, i64 %nt_s
  %s_row  = getelementptr inbounds <2 x half>, ptr addrspace(1) %s_base, i64 %col64

  %Mm1    = sub i32 %M, 1
  %m0_raw = add i32 %mbase, %col
  %m0_lt  = icmp ult i32 %m0_raw, %M
  %m0_cl  = select i1 %m0_lt, i32 %m0_raw, i32 %Mm1
  %m0_tb  = lshr i32 %m0_cl, 4
  %m0_ml  = and i32 %m0_cl, 15
  %m0_t64 = zext i32 %m0_tb to i64
  %m0_l64 = zext i32 %m0_ml to i64
  %m0_tnb = mul i64 %m0_t64, %nblk64
  %m0_x0  = shl i64 %m0_tnb, 12
  %m0_l16 = shl i64 %m0_l64, 4
  %x0_off = add i64 %m0_x0, %m0_l16
  %x_row0 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x0_off
  %m0_s0  = shl i64 %m0_tnb, 4
  %xs0_o  = add i64 %m0_s0, %m0_l64
  %xs_r0  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs0_o
  %xu_r0  = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %xs0_o

  %m_hi   = add i32 %mbase, 16
  %m1_raw = add i32 %m_hi, %col
  %m1_lt  = icmp ult i32 %m1_raw, %M
  %m1_cl  = select i1 %m1_lt, i32 %m1_raw, i32 %Mm1
  %m1_tb  = lshr i32 %m1_cl, 4
  %m1_ml  = and i32 %m1_cl, 15
  %m1_t64 = zext i32 %m1_tb to i64
  %m1_l64 = zext i32 %m1_ml to i64
  %m1_tnb = mul i64 %m1_t64, %nblk64
  %m1_x0  = shl i64 %m1_tnb, 12
  %m1_l16 = shl i64 %m1_l64, 4
  %x1_off = add i64 %m1_x0, %m1_l16
  %x_row1 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x1_off
  %m1_s0  = shl i64 %m1_tnb, 4
  %xs1_o  = add i64 %m1_s0, %m1_l64
  %xs_r1  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs1_o
  %xu_r1  = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %xs1_o
  %bp_b   = shl i32 %half, 2
  br label %blk_loop

blk_loop:
  %blk  = phi i32 [ 0, %entry ], [ %blk_n, %blk_done ]
  %acc0 = phi <8 x float> [ zeroinitializer, %entry ], [ %acc0_m, %blk_done ]
  %acc1 = phi <8 x float> [ zeroinitializer, %entry ], [ %acc1_m, %blk_done ]
  %cblk = icmp ult i32 %blk, %nblk
  br i1 %cblk, label %blk_body, label %reduce_out

blk_body:
  %blk64 = zext i32 %blk to i64
  %boff  = shl i64 %blk64, 11
  %pw    = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  %k_b0  = shl i64 %blk64, 12
  br label %g_loop

g_loop:
  %g     = phi i32 [ 0, %blk_body ], [ %g_n, %g_loop ]
  %ia0   = phi <8 x i32> [ zeroinitializer, %blk_body ], [ %aq0hi, %g_loop ]
  %ia1   = phi <8 x i32> [ zeroinitializer, %blk_body ], [ %aq1hi, %g_loop ]
  %g64   = zext i32 %g to i64
  %g512  = shl i64 %g64, 9
  %pqs0  = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 %g512
  %pqs1  = getelementptr inbounds i8, ptr addrspace(1) %pqs0, i64 256
  %qs0   = load <4 x i32>, ptr addrspace(1) %pqs0, align 16
  %qs1   = load <4 x i32>, ptr addrspace(1) %pqs1, align 16

  %wlo0  = and <4 x i32> %qs0, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %wlo1  = and <4 x i32> %qs1, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %g1024 = shl i64 %g64, 10
  %k_lo  = add i64 %k_b0, %g1024

  %px0a  = getelementptr inbounds i8, ptr addrspace(1) %x_row0, i64 %k_lo
  %px0b  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 256
  %px1a  = getelementptr inbounds i8, ptr addrspace(1) %x_row1, i64 %k_lo
  %px1b  = getelementptr inbounds i8, ptr addrspace(1) %px1a, i64 256
  %xa0a  = load <4 x i32>, ptr addrspace(1) %px0a, align 16
  %xa0b  = load <4 x i32>, ptr addrspace(1) %px0b, align 16
  %xa1a  = load <4 x i32>, ptr addrspace(1) %px1a, align 16
  %xa1b  = load <4 x i32>, ptr addrspace(1) %px1b, align 16
  %aq0l0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0a, i1 false, <4 x i32> %wlo0, <8 x i32> %ia0, i1 false)
  %aq0lo = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0b, i1 false, <4 x i32> %wlo1, <8 x i32> %aq0l0, i1 false)
  %aq1l0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1a, i1 false, <4 x i32> %wlo0, <8 x i32> %ia1, i1 false)
  %aq1lo = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1b, i1 false, <4 x i32> %wlo1, <8 x i32> %aq1l0, i1 false)

  %qs0h  = lshr <4 x i32> %qs0, <i32 4, i32 4, i32 4, i32 4>
  %qs1h  = lshr <4 x i32> %qs1, <i32 4, i32 4, i32 4, i32 4>
  %whi0  = and <4 x i32> %qs0h, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %whi1  = and <4 x i32> %qs1h, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %px0c  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 512
  %px0d  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 768
  %px1c  = getelementptr inbounds i8, ptr addrspace(1) %px1a, i64 512
  %px1d  = getelementptr inbounds i8, ptr addrspace(1) %px1a, i64 768
  %xa0c  = load <4 x i32>, ptr addrspace(1) %px0c, align 16
  %xa0d  = load <4 x i32>, ptr addrspace(1) %px0d, align 16
  %xa1c  = load <4 x i32>, ptr addrspace(1) %px1c, align 16
  %xa1d  = load <4 x i32>, ptr addrspace(1) %px1d, align 16
  %aq0h0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0c, i1 false, <4 x i32> %whi0, <8 x i32> %aq0lo, i1 false)
  %aq0hi = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0d, i1 false, <4 x i32> %whi1, <8 x i32> %aq0h0, i1 false)
  %aq1h0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1c, i1 false, <4 x i32> %whi0, <8 x i32> %aq1lo, i1 false)
  %aq1hi = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1d, i1 false, <4 x i32> %whi1, <8 x i32> %aq1h0, i1 false)

  %g_n   = add i32 %g, 1
  %cg    = icmp ult i32 %g_n, 4
  br i1 %cg, label %g_loop, label %blk_done

blk_done:
  %bs16   = shl i64 %blk64, 4
  %psm    = getelementptr inbounds <2 x half>, ptr addrspace(1) %s_row, i64 %bs16
  %smh    = load <2 x half>, ptr addrspace(1) %psm, align 4
  %sm     = fpext <2 x half> %smh to <2 x float>
  %sc     = extractelement <2 x float> %sm, i32 0
  %mn     = extractelement <2 x float> %sm, i32 1
  %pxs0   = getelementptr inbounds float, ptr addrspace(1) %xs_r0, i64 %bs16
  %xs0f   = load float, ptr addrspace(1) %pxs0, align 4
  %xs0i   = bitcast float %xs0f to i32
  %acc0_q = call <8 x float> @wmma_acc8_bp(<8 x float> %acc0, <8 x i32> %aq0hi, float %sc, i32 %xs0i, i32 %bp_b)
  %pxu0   = getelementptr inbounds float, ptr addrspace(1) %xu_r0, i64 %bs16
  %xu0f   = load float, ptr addrspace(1) %pxu0, align 4
  %xu0i   = bitcast float %xu0f to i32
  %acc0_m = call <8 x float> @wmma_add_mn8_bp(<8 x float> %acc0_q, float %mn, i32 %xu0i, i32 %bp_b)
  %pxs1   = getelementptr inbounds float, ptr addrspace(1) %xs_r1, i64 %bs16
  %xs1f   = load float, ptr addrspace(1) %pxs1, align 4
  %xs1i   = bitcast float %xs1f to i32
  %acc1_q = call <8 x float> @wmma_acc8_bp(<8 x float> %acc1, <8 x i32> %aq1hi, float %sc, i32 %xs1i, i32 %bp_b)
  %pxu1   = getelementptr inbounds float, ptr addrspace(1) %xu_r1, i64 %bs16
  %xu1f   = load float, ptr addrspace(1) %pxu1, align 4
  %xu1i   = bitcast float %xu1f to i32
  %acc1_m = call <8 x float> @wmma_add_mn8_bp(<8 x float> %acc1_q, float %mn, i32 %xu1i, i32 %bp_b)
  %blk_n  = add i32 %blk, 1
  br label %blk_loop

reduce_out:
  %half_r = lshr i32 %bp_b, 2
  %wb_lds = shl i32 %wave, 4
  %sb0 = add i32 %wb_lds, %half_r
  %sb1 = add i32 %sb0, 2
  %sb2 = add i32 %sb0, 4
  %sb3 = add i32 %sb0, 6
  %sb4 = add i32 %sb0, 8
  %sb5 = add i32 %sb0, 10
  %sb6 = add i32 %sb0, 12
  %sb7 = add i32 %sb0, 14

  %a0_0 = extractelement <8 x float> %acc0, i32 0
  %v0_0 = select i1 %n_ok, float %a0_0, float -1.0e30
  call void @w16_argmax_st(float %v0_0, i32 %n_raw, i32 %sb0, i32 %col)
  %a0_1 = extractelement <8 x float> %acc0, i32 1
  %v0_1 = select i1 %n_ok, float %a0_1, float -1.0e30
  call void @w16_argmax_st(float %v0_1, i32 %n_raw, i32 %sb1, i32 %col)
  %a0_2 = extractelement <8 x float> %acc0, i32 2
  %v0_2 = select i1 %n_ok, float %a0_2, float -1.0e30
  call void @w16_argmax_st(float %v0_2, i32 %n_raw, i32 %sb2, i32 %col)
  %a0_3 = extractelement <8 x float> %acc0, i32 3
  %v0_3 = select i1 %n_ok, float %a0_3, float -1.0e30
  call void @w16_argmax_st(float %v0_3, i32 %n_raw, i32 %sb3, i32 %col)
  %a0_4 = extractelement <8 x float> %acc0, i32 4
  %v0_4 = select i1 %n_ok, float %a0_4, float -1.0e30
  call void @w16_argmax_st(float %v0_4, i32 %n_raw, i32 %sb4, i32 %col)
  %a0_5 = extractelement <8 x float> %acc0, i32 5
  %v0_5 = select i1 %n_ok, float %a0_5, float -1.0e30
  call void @w16_argmax_st(float %v0_5, i32 %n_raw, i32 %sb5, i32 %col)
  %a0_6 = extractelement <8 x float> %acc0, i32 6
  %v0_6 = select i1 %n_ok, float %a0_6, float -1.0e30
  call void @w16_argmax_st(float %v0_6, i32 %n_raw, i32 %sb6, i32 %col)
  %a0_7 = extractelement <8 x float> %acc0, i32 7
  %v0_7 = select i1 %n_ok, float %a0_7, float -1.0e30
  call void @w16_argmax_st(float %v0_7, i32 %n_raw, i32 %sb7, i32 %col)
  call void @wg_barrier()
  call void @wg_lm_red_st(ptr addrspace(1) %out_v, ptr addrspace(1) %out_i, i32 %tid, i32 %mbase, i32 %M, i32 %n_wgx, i32 %n_wg)
  call void @wg_barrier()

  %a1_0 = extractelement <8 x float> %acc1, i32 0
  %v1_0 = select i1 %n_ok, float %a1_0, float -1.0e30
  call void @w16_argmax_st(float %v1_0, i32 %n_raw, i32 %sb0, i32 %col)
  %a1_1 = extractelement <8 x float> %acc1, i32 1
  %v1_1 = select i1 %n_ok, float %a1_1, float -1.0e30
  call void @w16_argmax_st(float %v1_1, i32 %n_raw, i32 %sb1, i32 %col)
  %a1_2 = extractelement <8 x float> %acc1, i32 2
  %v1_2 = select i1 %n_ok, float %a1_2, float -1.0e30
  call void @w16_argmax_st(float %v1_2, i32 %n_raw, i32 %sb2, i32 %col)
  %a1_3 = extractelement <8 x float> %acc1, i32 3
  %v1_3 = select i1 %n_ok, float %a1_3, float -1.0e30
  call void @w16_argmax_st(float %v1_3, i32 %n_raw, i32 %sb3, i32 %col)
  %a1_4 = extractelement <8 x float> %acc1, i32 4
  %v1_4 = select i1 %n_ok, float %a1_4, float -1.0e30
  call void @w16_argmax_st(float %v1_4, i32 %n_raw, i32 %sb4, i32 %col)
  %a1_5 = extractelement <8 x float> %acc1, i32 5
  %v1_5 = select i1 %n_ok, float %a1_5, float -1.0e30
  call void @w16_argmax_st(float %v1_5, i32 %n_raw, i32 %sb5, i32 %col)
  %a1_6 = extractelement <8 x float> %acc1, i32 6
  %v1_6 = select i1 %n_ok, float %a1_6, float -1.0e30
  call void @w16_argmax_st(float %v1_6, i32 %n_raw, i32 %sb6, i32 %col)
  %a1_7 = extractelement <8 x float> %acc1, i32 7
  %v1_7 = select i1 %n_ok, float %a1_7, float -1.0e30
  call void @w16_argmax_st(float %v1_7, i32 %n_raw, i32 %sb7, i32 %col)
  call void @wg_barrier()
  call void @wg_lm_red_st(ptr addrspace(1) %out_v, ptr addrspace(1) %out_i, i32 %tid, i32 %m_hi, i32 %M, i32 %n_wgx, i32 %n_wg)
  ret void
}

; 11d. glim_lmhead_argmax_wmma64_w32 — Single-Weight-Read 64-Token Fused LM-Head Argmax (saves ~4 ms on B=33..64!)
define internal void @lm_red_tile16(
    <8 x float> %acc, i1 %n_ok, i32 %n_raw, i32 %sb0, i32 %col, i32 %tid,
    ptr addrspace(1) %out_v, ptr addrspace(1) %out_i, i32 %mbase, i32 %M, i32 %n_wgx, i32 %n_wg) alwaysinline {
  %sb1 = add i32 %sb0, 2
  %sb2 = add i32 %sb0, 4
  %sb3 = add i32 %sb0, 6
  %sb4 = add i32 %sb0, 8
  %sb5 = add i32 %sb0, 10
  %sb6 = add i32 %sb0, 12
  %sb7 = add i32 %sb0, 14
  %a0 = extractelement <8 x float> %acc, i32 0
  %v0 = select i1 %n_ok, float %a0, float -1.0e30
  call void @w16_argmax_st(float %v0, i32 %n_raw, i32 %sb0, i32 %col)
  %a1 = extractelement <8 x float> %acc, i32 1
  %v1 = select i1 %n_ok, float %a1, float -1.0e30
  call void @w16_argmax_st(float %v1, i32 %n_raw, i32 %sb1, i32 %col)
  %a2 = extractelement <8 x float> %acc, i32 2
  %v2 = select i1 %n_ok, float %a2, float -1.0e30
  call void @w16_argmax_st(float %v2, i32 %n_raw, i32 %sb2, i32 %col)
  %a3 = extractelement <8 x float> %acc, i32 3
  %v3 = select i1 %n_ok, float %a3, float -1.0e30
  call void @w16_argmax_st(float %v3, i32 %n_raw, i32 %sb3, i32 %col)
  %a4 = extractelement <8 x float> %acc, i32 4
  %v4 = select i1 %n_ok, float %a4, float -1.0e30
  call void @w16_argmax_st(float %v4, i32 %n_raw, i32 %sb4, i32 %col)
  %a5 = extractelement <8 x float> %acc, i32 5
  %v5 = select i1 %n_ok, float %a5, float -1.0e30
  call void @w16_argmax_st(float %v5, i32 %n_raw, i32 %sb5, i32 %col)
  %a6 = extractelement <8 x float> %acc, i32 6
  %v6 = select i1 %n_ok, float %a6, float -1.0e30
  call void @w16_argmax_st(float %v6, i32 %n_raw, i32 %sb6, i32 %col)
  %a7 = extractelement <8 x float> %acc, i32 7
  %v7 = select i1 %n_ok, float %a7, float -1.0e30
  call void @w16_argmax_st(float %v7, i32 %n_raw, i32 %sb7, i32 %col)
  call void @wg_barrier()
  call void @wg_lm_red_st(ptr addrspace(1) %out_v, ptr addrspace(1) %out_i, i32 %tid, i32 %mbase, i32 %M, i32 %n_wgx, i32 %n_wg)
  call void @wg_barrier()
  ret void
}

define amdgpu_kernel void @glim_lmhead_argmax_wmma64_w32(
    ptr addrspace(1) noalias readonly %w_nib,
    ptr addrspace(1) noalias readonly %w_scmn,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %x_sum256,
    ptr addrspace(1) noalias writeonly %out_v,
    ptr addrspace(1) noalias writeonly %out_i,
    i32 %N, i32 %K, i32 %M) #5 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %col   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4

  %Nt64  = add i32 %N, 63
  %n_wgx = lshr i32 %Nt64, 6
  %btile = udiv i32 %gid, %n_wgx
  %n_wg  = urem i32 %gid, %n_wgx
  %mbase = shl i32 %btile, 6
  %nwg64 = shl i32 %n_wg, 6
  %w16   = shl i32 %wave, 4
  %nbase = add i32 %nwg64, %w16

  %nblk   = lshr i32 %K, 8
  %nblk64 = zext i32 %nblk to i64
  %K64    = zext i32 %K to i64
  %K16    = shl i64 %K64, 4
  %K32    = shl i64 %K64, 5
  %K48    = add i64 %K32, %K16
  %nb16   = shl i64 %nblk64, 4
  %nb32   = shl i64 %nblk64, 5
  %nb48   = add i64 %nb32, %nb16

  %Nm1    = sub i32 %N, 1
  %n_raw  = add i32 %nbase, %col
  %n_ok   = icmp ult i32 %n_raw, %N
  %nt_raw = lshr i32 %nbase, 4
  %nt_max = lshr i32 %Nm1, 4
  %ntile  = select i1 %n_ok, i32 %nt_raw, i32 %nt_max
  %nt64   = zext i32 %ntile to i64
  %col64  = zext i32 %col to i64
  %col16  = shl i64 %col64, 4
  %nt_nb  = mul i64 %nt64, %nblk64
  %nt_b   = shl i64 %nt_nb, 11
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %w_nib, i64 %nt_b
  %w_row  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %col16
  %nt_s   = shl i64 %nt_nb, 4
  %s_base = getelementptr inbounds <2 x half>, ptr addrspace(1) %w_scmn, i64 %nt_s
  %s_row  = getelementptr inbounds <2 x half>, ptr addrspace(1) %s_base, i64 %col64

  %mb64   = zext i32 %mbase to i64
  %mb_x0  = mul i64 %mb64, %K64
  %x0_off = add i64 %mb_x0, %col16
  %x_row0 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x0_off
  %mb_s0  = mul i64 %mb64, %nblk64
  %xs0_o  = add i64 %mb_s0, %col64
  %xs_r0  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs0_o
  %xu_r0  = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %xs0_o
  %bp_b   = shl i32 %half, 2
  br label %blk_loop

blk_loop:
  %blk  = phi i32 [ 0, %entry ], [ %blk_n, %blk_done ]
  %acc0 = phi <8 x float> [ zeroinitializer, %entry ], [ %acc0_m, %blk_done ]
  %acc1 = phi <8 x float> [ zeroinitializer, %entry ], [ %acc1_m, %blk_done ]
  %acc2 = phi <8 x float> [ zeroinitializer, %entry ], [ %acc2_m, %blk_done ]
  %acc3 = phi <8 x float> [ zeroinitializer, %entry ], [ %acc3_m, %blk_done ]
  %cblk = icmp ult i32 %blk, %nblk
  br i1 %cblk, label %blk_body, label %reduce_out

blk_body:
  %blk64 = zext i32 %blk to i64
  %boff  = shl i64 %blk64, 11
  %pw    = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  %k_b0  = shl i64 %blk64, 12
  br label %g_loop

g_loop:
  %g     = phi i32 [ 0, %blk_body ], [ %g_n, %g_loop ]
  %ia0   = phi <8 x i32> [ zeroinitializer, %blk_body ], [ %aq0hi, %g_loop ]
  %ia1   = phi <8 x i32> [ zeroinitializer, %blk_body ], [ %aq1hi, %g_loop ]
  %ia2   = phi <8 x i32> [ zeroinitializer, %blk_body ], [ %aq2hi, %g_loop ]
  %ia3   = phi <8 x i32> [ zeroinitializer, %blk_body ], [ %aq3hi, %g_loop ]
  %g64   = zext i32 %g to i64
  %g512  = shl i64 %g64, 9
  %pqs0  = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 %g512
  %pqs1  = getelementptr inbounds i8, ptr addrspace(1) %pqs0, i64 256
  %qs0   = load <4 x i32>, ptr addrspace(1) %pqs0, align 16
  %qs1   = load <4 x i32>, ptr addrspace(1) %pqs1, align 16

  %wlo0  = and <4 x i32> %qs0, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %wlo1  = and <4 x i32> %qs1, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %g1024 = shl i64 %g64, 10
  %k_lo  = add i64 %k_b0, %g1024

  %px0a  = getelementptr inbounds i8, ptr addrspace(1) %x_row0, i64 %k_lo
  %px0b  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 256
  %xa0a  = load <4 x i32>, ptr addrspace(1) %px0a, align 16
  %xa0b  = load <4 x i32>, ptr addrspace(1) %px0b, align 16
  %aq0l0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0a, i1 false, <4 x i32> %wlo0, <8 x i32> %ia0, i1 false)
  %aq0lo = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0b, i1 false, <4 x i32> %wlo1, <8 x i32> %aq0l0, i1 false)

  %px1a  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 %K16
  %px1b  = getelementptr inbounds i8, ptr addrspace(1) %px1a, i64 256
  %xa1a  = load <4 x i32>, ptr addrspace(1) %px1a, align 16
  %xa1b  = load <4 x i32>, ptr addrspace(1) %px1b, align 16
  %aq1l0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1a, i1 false, <4 x i32> %wlo0, <8 x i32> %ia1, i1 false)
  %aq1lo = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1b, i1 false, <4 x i32> %wlo1, <8 x i32> %aq1l0, i1 false)

  %px2a  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 %K32
  %px2b  = getelementptr inbounds i8, ptr addrspace(1) %px2a, i64 256
  %xa2a  = load <4 x i32>, ptr addrspace(1) %px2a, align 16
  %xa2b  = load <4 x i32>, ptr addrspace(1) %px2b, align 16
  %aq2l0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa2a, i1 false, <4 x i32> %wlo0, <8 x i32> %ia2, i1 false)
  %aq2lo = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa2b, i1 false, <4 x i32> %wlo1, <8 x i32> %aq2l0, i1 false)

  %px3a  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 %K48
  %px3b  = getelementptr inbounds i8, ptr addrspace(1) %px3a, i64 256
  %xa3a  = load <4 x i32>, ptr addrspace(1) %px3a, align 16
  %xa3b  = load <4 x i32>, ptr addrspace(1) %px3b, align 16
  %aq3l0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa3a, i1 false, <4 x i32> %wlo0, <8 x i32> %ia3, i1 false)
  %aq3lo = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa3b, i1 false, <4 x i32> %wlo1, <8 x i32> %aq3l0, i1 false)

  %qs0h  = lshr <4 x i32> %qs0, <i32 4, i32 4, i32 4, i32 4>
  %qs1h  = lshr <4 x i32> %qs1, <i32 4, i32 4, i32 4, i32 4>
  %whi0  = and <4 x i32> %qs0h, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %whi1  = and <4 x i32> %qs1h, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>

  %px0c  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 512
  %px0d  = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 768
  %xa0c  = load <4 x i32>, ptr addrspace(1) %px0c, align 16
  %xa0d  = load <4 x i32>, ptr addrspace(1) %px0d, align 16
  %aq0h0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0c, i1 false, <4 x i32> %whi0, <8 x i32> %aq0lo, i1 false)
  %aq0hi = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0d, i1 false, <4 x i32> %whi1, <8 x i32> %aq0h0, i1 false)

  %px1c  = getelementptr inbounds i8, ptr addrspace(1) %px1a, i64 512
  %px1d  = getelementptr inbounds i8, ptr addrspace(1) %px1a, i64 768
  %xa1c  = load <4 x i32>, ptr addrspace(1) %px1c, align 16
  %xa1d  = load <4 x i32>, ptr addrspace(1) %px1d, align 16
  %aq1h0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1c, i1 false, <4 x i32> %whi0, <8 x i32> %aq1lo, i1 false)
  %aq1hi = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1d, i1 false, <4 x i32> %whi1, <8 x i32> %aq1h0, i1 false)

  %px2c  = getelementptr inbounds i8, ptr addrspace(1) %px2a, i64 512
  %px2d  = getelementptr inbounds i8, ptr addrspace(1) %px2a, i64 768
  %xa2c  = load <4 x i32>, ptr addrspace(1) %px2c, align 16
  %xa2d  = load <4 x i32>, ptr addrspace(1) %px2d, align 16
  %aq2h0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa2c, i1 false, <4 x i32> %whi0, <8 x i32> %aq2lo, i1 false)
  %aq2hi = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa2d, i1 false, <4 x i32> %whi1, <8 x i32> %aq2h0, i1 false)

  %px3c  = getelementptr inbounds i8, ptr addrspace(1) %px3a, i64 512
  %px3d  = getelementptr inbounds i8, ptr addrspace(1) %px3a, i64 768
  %xa3c  = load <4 x i32>, ptr addrspace(1) %px3c, align 16
  %xa3d  = load <4 x i32>, ptr addrspace(1) %px3d, align 16
  %aq3h0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa3c, i1 false, <4 x i32> %whi0, <8 x i32> %aq3lo, i1 false)
  %aq3hi = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa3d, i1 false, <4 x i32> %whi1, <8 x i32> %aq3h0, i1 false)

  %g_n   = add i32 %g, 1
  %cg    = icmp ult i32 %g_n, 4
  br i1 %cg, label %g_loop, label %blk_done

blk_done:
  %bs16   = shl i64 %blk64, 4
  %psm    = getelementptr inbounds <2 x half>, ptr addrspace(1) %s_row, i64 %bs16
  %smh    = load <2 x half>, ptr addrspace(1) %psm, align 4
  %sm     = fpext <2 x half> %smh to <2 x float>
  %sc     = extractelement <2 x float> %sm, i32 0
  %mn     = extractelement <2 x float> %sm, i32 1

  %pxs0   = getelementptr inbounds float, ptr addrspace(1) %xs_r0, i64 %bs16
  %xs0f   = load float, ptr addrspace(1) %pxs0, align 4
  %xs0i   = bitcast float %xs0f to i32
  %acc0_q = call <8 x float> @wmma_acc8_bp(<8 x float> %acc0, <8 x i32> %aq0hi, float %sc, i32 %xs0i, i32 %bp_b)
  %pxu0   = getelementptr inbounds float, ptr addrspace(1) %xu_r0, i64 %bs16
  %xu0f   = load float, ptr addrspace(1) %pxu0, align 4
  %xu0i   = bitcast float %xu0f to i32
  %acc0_m = call <8 x float> @wmma_add_mn8_bp(<8 x float> %acc0_q, float %mn, i32 %xu0i, i32 %bp_b)

  %pxs1   = getelementptr inbounds float, ptr addrspace(1) %pxs0, i64 %nb16
  %xs1f   = load float, ptr addrspace(1) %pxs1, align 4
  %xs1i   = bitcast float %xs1f to i32
  %acc1_q = call <8 x float> @wmma_acc8_bp(<8 x float> %acc1, <8 x i32> %aq1hi, float %sc, i32 %xs1i, i32 %bp_b)
  %pxu1   = getelementptr inbounds float, ptr addrspace(1) %pxu0, i64 %nb16
  %xu1f   = load float, ptr addrspace(1) %pxu1, align 4
  %xu1i   = bitcast float %xu1f to i32
  %acc1_m = call <8 x float> @wmma_add_mn8_bp(<8 x float> %acc1_q, float %mn, i32 %xu1i, i32 %bp_b)

  %pxs2   = getelementptr inbounds float, ptr addrspace(1) %pxs0, i64 %nb32
  %xs2f   = load float, ptr addrspace(1) %pxs2, align 4
  %xs2i   = bitcast float %xs2f to i32
  %acc2_q = call <8 x float> @wmma_acc8_bp(<8 x float> %acc2, <8 x i32> %aq2hi, float %sc, i32 %xs2i, i32 %bp_b)
  %pxu2   = getelementptr inbounds float, ptr addrspace(1) %pxu0, i64 %nb32
  %xu2f   = load float, ptr addrspace(1) %pxu2, align 4
  %xu2i   = bitcast float %xu2f to i32
  %acc2_m = call <8 x float> @wmma_add_mn8_bp(<8 x float> %acc2_q, float %mn, i32 %xu2i, i32 %bp_b)

  %pxs3   = getelementptr inbounds float, ptr addrspace(1) %pxs0, i64 %nb48
  %xs3f   = load float, ptr addrspace(1) %pxs3, align 4
  %xs3i   = bitcast float %xs3f to i32
  %acc3_q = call <8 x float> @wmma_acc8_bp(<8 x float> %acc3, <8 x i32> %aq3hi, float %sc, i32 %xs3i, i32 %bp_b)
  %pxu3   = getelementptr inbounds float, ptr addrspace(1) %pxu0, i64 %nb48
  %xu3f   = load float, ptr addrspace(1) %pxu3, align 4
  %xu3i   = bitcast float %xu3f to i32
  %acc3_m = call <8 x float> @wmma_add_mn8_bp(<8 x float> %acc3_q, float %mn, i32 %xu3i, i32 %bp_b)

  %blk_n  = add i32 %blk, 1
  br label %blk_loop

reduce_out:
  %half_r = lshr i32 %bp_b, 2
  %wb_lds = shl i32 %wave, 4
  %sb0    = add i32 %wb_lds, %half_r
  %m1     = add i32 %mbase, 16
  %m2     = add i32 %mbase, 32
  %m3     = add i32 %mbase, 48
  call void @lm_red_tile16(<8 x float> %acc0, i1 %n_ok, i32 %n_raw, i32 %sb0, i32 %col, i32 %tid, ptr addrspace(1) %out_v, ptr addrspace(1) %out_i, i32 %mbase, i32 %M, i32 %n_wgx, i32 %n_wg)
  call void @lm_red_tile16(<8 x float> %acc1, i1 %n_ok, i32 %n_raw, i32 %sb0, i32 %col, i32 %tid, ptr addrspace(1) %out_v, ptr addrspace(1) %out_i, i32 %m1,    i32 %M, i32 %n_wgx, i32 %n_wg)
  call void @lm_red_tile16(<8 x float> %acc2, i1 %n_ok, i32 %n_raw, i32 %sb0, i32 %col, i32 %tid, ptr addrspace(1) %out_v, ptr addrspace(1) %out_i, i32 %m2,    i32 %M, i32 %n_wgx, i32 %n_wg)
  call void @lm_red_tile16(<8 x float> %acc3, i1 %n_ok, i32 %n_raw, i32 %sb0, i32 %col, i32 %tid, ptr addrspace(1) %out_v, ptr addrspace(1) %out_i, i32 %m3,    i32 %M, i32 %n_wgx, i32 %n_wg)
  ret void
}

; 13b. glim_gemm_q8_wmma16_w32 — 1-Wave 16N-per-WG Symmetric INT8 Q8_256 x Q8_256 WMMA (100% CU saturation on N=1664 & N=256!)
define amdgpu_kernel void @glim_gemm_q8_wmma16_w32(
    ptr addrspace(1) noalias readonly %w_i8,
    ptr addrspace(1) noalias readonly %w_sc,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias writeonly %y_f32,
    i32 %N, i32 %K, i32 %M) #1 {
entry:
  %lane  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %col   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4

  %nbase = shl i32 %gid, 4
  %ok_n  = icmp ult i32 %nbase, %N
  br i1 %ok_n, label %setup, label %exit

setup:
  %nblk   = lshr i32 %K, 8
  %nblk64 = zext i32 %nblk to i64
  %K64    = zext i32 %K to i64
  %N64    = zext i32 %N to i64

  %Nm1    = sub i32 %N, 1
  %n_raw  = add i32 %nbase, %col
  %n_ok   = icmp ult i32 %n_raw, %N
  %n_clmp = select i1 %n_ok, i32 %n_raw, i32 %Nm1
  %nc64s  = zext i32 %n_clmp to i64
  %w_off  = mul i64 %nc64s, %K64
  %w_row  = getelementptr inbounds i8, ptr addrspace(1) %w_i8, i64 %w_off
  %s_off  = mul i64 %nc64s, %nblk64
  %s_row  = getelementptr inbounds float, ptr addrspace(1) %w_sc, i64 %s_off

  %Mm1    = sub i32 %M, 1
  %m0_lt  = icmp ult i32 %col, %M
  %m0_cl  = select i1 %m0_lt, i32 %col, i32 %Mm1
  %m0_c64 = zext i32 %m0_cl to i64
  %m0_16  = shl i64 %m0_c64, 4
  %x_row0 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %m0_16
  %xs_r0  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %m0_c64
  %bp_b   = shl i32 %half, 2
  br label %blk_loop

blk_loop:
  %blk  = phi i32 [ 0, %setup ], [ %blk_n, %blk_done ]
  %acc0 = phi <8 x float> [ zeroinitializer, %setup ], [ %acc0_q, %blk_done ]
  %cblk = icmp ult i32 %blk, %nblk
  br i1 %cblk, label %blk_body, label %store_out

blk_body:
  %blk64 = zext i32 %blk to i64
  %k_b0  = shl i64 %blk64, 8
  %x_b0  = shl i64 %blk64, 12
  %pw    = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %k_b0
  %px    = getelementptr inbounds i8, ptr addrspace(1) %x_row0, i64 %x_b0
  br label %g_loop

g_loop:
  %g     = phi i32 [ 0, %blk_body ], [ %g_n, %g_loop ]
  %ia0   = phi <8 x i32> [ zeroinitializer, %blk_body ], [ %aq3, %g_loop ]
  %g64   = zext i32 %g to i64
  %g64x  = shl i64 %g64, 6
  %g1024 = shl i64 %g64, 10
  %pw0   = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 %g64x
  %pw1   = getelementptr inbounds i8, ptr addrspace(1) %pw0, i64 16
  %px0   = getelementptr inbounds i8, ptr addrspace(1) %px, i64 %g1024
  %px1   = getelementptr inbounds i8, ptr addrspace(1) %px0, i64 256
  %wa0   = load <4 x i32>, ptr addrspace(1) %pw0, align 16
  %wa1   = load <4 x i32>, ptr addrspace(1) %pw1, align 16
  %xa0   = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xa1   = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %aq0   = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0, i1 true, <4 x i32> %wa0, <8 x i32> %ia0, i1 false)
  %aq1   = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1, i1 true, <4 x i32> %wa1, <8 x i32> %aq0, i1 false)

  %pw2   = getelementptr inbounds i8, ptr addrspace(1) %pw0, i64 32
  %pw3   = getelementptr inbounds i8, ptr addrspace(1) %pw0, i64 48
  %px2   = getelementptr inbounds i8, ptr addrspace(1) %px0, i64 512
  %px3   = getelementptr inbounds i8, ptr addrspace(1) %px0, i64 768
  %wa2   = load <4 x i32>, ptr addrspace(1) %pw2, align 16
  %wa3   = load <4 x i32>, ptr addrspace(1) %pw3, align 16
  %xa2   = load <4 x i32>, ptr addrspace(1) %px2, align 16
  %xa3   = load <4 x i32>, ptr addrspace(1) %px3, align 16
  %aq2   = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa2, i1 true, <4 x i32> %wa2, <8 x i32> %aq1, i1 false)
  %aq3   = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa3, i1 true, <4 x i32> %wa3, <8 x i32> %aq2, i1 false)

  %g_n   = add i32 %g, 1
  %cg    = icmp ult i32 %g_n, 4
  br i1 %cg, label %g_loop, label %blk_done

blk_done:
  %psc    = getelementptr inbounds float, ptr addrspace(1) %s_row, i64 %blk64
  %wsc    = load float, ptr addrspace(1) %psc, align 4
  %bs16   = shl i64 %blk64, 4
  %pxs    = getelementptr inbounds float, ptr addrspace(1) %xs_r0, i64 %bs16
  %xsf    = load float, ptr addrspace(1) %pxs, align 4
  %xsi    = bitcast float %xsf to i32
  %acc0_q = call <8 x float> @wmma_acc8_bp(<8 x float> %acc0, <8 x i32> %aq3, float %wsc, i32 %xsi, i32 %bp_b)
  %blk_n  = add i32 %blk, 1
  br label %blk_loop

store_out:
  br i1 %n_ok, label %do_store, label %exit

do_store:
  %nc64   = zext i32 %n_clmp to i64
  %half_s = lshr i32 %bp_b, 2
  call void @wmma_st8(<8 x float> %acc0, ptr addrspace(1) %y_f32, i64 %nc64, i64 %N64, i32 %half_s, i32 %M)
  br label %exit

exit:
  ret void
}

; 14. glim_df_conv2_w32
define amdgpu_kernel void @glim_df_conv2_w32(
    ptr addrspace(1) noalias readonly %hidden,
    ptr addrspace(1) noalias readonly %dyn,
    ptr addrspace(1) noalias readonly %base,
    ptr addrspace(1) %out,
    i32 %B, i32 %D, i32 %side, i32 %mode) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %g7  = shl i32 %gid, 7
  %idx = add i32 %g7, %tid
  %tot = mul i32 %B, %D
  %ok  = icmp ult i32 %idx, %tot
  br i1 %ok, label %work, label %exit

work:
  %b     = udiv i32 %idx, %D
  %i     = urem i32 %idx, %D
  %ngrp  = lshr i32 %D, 4
  %grp   = lshr i32 %i, 4
  %dyn_s = shl i32 %ngrp, 2
  %ng2   = shl i32 %ngrp, 1
  %s_off = mul i32 %side, %ng2
  %bd    = mul i32 %b, %dyn_s
  %bd_s  = add i32 %bd, %s_off
  %d0i   = add i32 %bd_s, %grp
  %d0_64 = zext i32 %d0i to i64
  %pd0   = getelementptr inbounds float, ptr addrspace(1) %dyn, i64 %d0_64
  %d0    = load float, ptr addrspace(1) %pd0, align 4

  %D2    = shl i32 %D, 1
  %bs_o  = mul i32 %side, %D2
  %b0i   = add i32 %bs_o, %i
  %b0_64 = zext i32 %b0i to i64
  %pb0   = getelementptr inbounds float, ptr addrspace(1) %base, i64 %b0_64
  %bv0   = load float, ptr addrspace(1) %pb0, align 4
  %w0    = fadd float %d0, %bv0

  %idx64 = zext i32 %idx to i64
  %ph0   = getelementptr inbounds float, ptr addrspace(1) %hidden, i64 %idx64
  %hv0   = load float, ptr addrspace(1) %ph0, align 4
  %acc0  = fmul float %w0, %hv0

  %has_p = icmp ugt i32 %b, 0
  br i1 %has_p, label %add_prev, label %store_res

add_prev:
  %d1i   = add i32 %d0i, %ngrp
  %d1_64 = zext i32 %d1i to i64
  %pd1   = getelementptr inbounds float, ptr addrspace(1) %dyn, i64 %d1_64
  %d1    = load float, ptr addrspace(1) %pd1, align 4
  %D64   = zext i32 %D to i64
  %b1_64 = add i64 %b0_64, %D64
  %pb1   = getelementptr inbounds float, ptr addrspace(1) %base, i64 %b1_64
  %bv1   = load float, ptr addrspace(1) %pb1, align 4
  %w1    = fadd float %d1, %bv1
  %pidx  = sub i64 %idx64, %D64
  %ph1   = getelementptr inbounds float, ptr addrspace(1) %hidden, i64 %pidx
  %hv1   = load float, ptr addrspace(1) %ph1, align 4
  %acc1  = call float @llvm.fma.f32(float %w1, float %hv1, float %acc0)
  br label %store_res

store_res:
  %acc  = phi float [ %acc0, %work ], [ %acc1, %add_prev ]
  %po   = getelementptr inbounds float, ptr addrspace(1) %out, i64 %idx64
  %is_a = icmp ne i32 %mode, 0
  br i1 %is_a, label %do_add, label %do_wr

do_add:
  %old = load float, ptr addrspace(1) %po, align 4
  %nw  = fadd float %old, %acc
  store float %nw, ptr addrspace(1) %po, align 4
  ret void

do_wr:
  store float %acc, ptr addrspace(1) %po, align 4
  ret void

exit:
  ret void
}

; 14b. glim_df_conv2_quant_w32 — Fused DFlash-2 Conv2 (side=0) + Q8_256 + x_sum256 (ZERO df_cin DRAM R/W!)
define amdgpu_kernel void @glim_df_conv2_quant_w32(
    ptr addrspace(1) noalias readonly %hidden,
    ptr addrspace(1) noalias readonly %dyn,
    ptr addrspace(1) noalias readonly %base,
    ptr addrspace(1) noalias writeonly %x_i8,
    ptr addrspace(1) noalias writeonly %x_sc,
    ptr addrspace(1) noalias writeonly %x_sum256,
    i32 %B, i32 %D) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %nblk  = lshr i32 %D, 8
  %totb  = mul i32 %B, %nblk
  %ok    = icmp ult i32 %gid, %totb
  br i1 %ok, label %work, label %exit

work:
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %b     = udiv i32 %gid, %nblk
  %blk   = urem i32 %gid, %nblk
  %b_off = shl i32 %blk, 8
  %i     = add i32 %b_off, %tid
  %b64   = zext i32 %b to i64
  %D64   = zext i32 %D to i64
  %i64   = zext i32 %i to i64
  %bD    = mul i64 %b64, %D64
  %idx64 = add i64 %bD, %i64

  %ngrp  = lshr i32 %D, 4
  %grp   = lshr i32 %i, 4
  %dyn_s = shl i32 %ngrp, 2
  %bd    = mul i32 %b, %dyn_s
  %d0i   = add i32 %bd, %grp
  %d0_64 = zext i32 %d0i to i64
  %pd0   = getelementptr inbounds float, ptr addrspace(1) %dyn, i64 %d0_64
  %d0    = load float, ptr addrspace(1) %pd0, align 4
  %pb0   = getelementptr inbounds float, ptr addrspace(1) %base, i64 %i64
  %bv0   = load float, ptr addrspace(1) %pb0, align 4
  %w0    = fadd float %d0, %bv0
  %ph0   = getelementptr inbounds float, ptr addrspace(1) %hidden, i64 %idx64
  %hv0   = load float, ptr addrspace(1) %ph0, align 4
  %acc0  = fmul float %w0, %hv0

  %has_p = icmp ugt i32 %b, 0
  br i1 %has_p, label %add_prev, label %quant

add_prev:
  %d1i   = add i32 %d0i, %ngrp
  %d1_64 = zext i32 %d1i to i64
  %pd1   = getelementptr inbounds float, ptr addrspace(1) %dyn, i64 %d1_64
  %d1    = load float, ptr addrspace(1) %pd1, align 4
  %b1_64 = add i64 %i64, %D64
  %pb1   = getelementptr inbounds float, ptr addrspace(1) %base, i64 %b1_64
  %bv1   = load float, ptr addrspace(1) %pb1, align 4
  %w1    = fadd float %d1, %bv1
  %pidx  = sub i64 %idx64, %D64
  %ph1   = getelementptr inbounds float, ptr addrspace(1) %hidden, i64 %pidx
  %hv1   = load float, ptr addrspace(1) %ph1, align 4
  %acc1  = call float @llvm.fma.f32(float %w1, float %hv1, float %acc0)
  br label %quant

quant:
  %v     = phi float [ %acc0, %work ], [ %acc1, %add_prev ]
  %av    = call float @llvm.fabs.f32(float %v)
  %wmax  = call float @w32_max(float %av)
  %is0   = icmp eq i32 %lane, 0
  br i1 %is0, label %st_m, label %syn_m

st_m:
  %w64a = zext i32 %wave to i64
  %pm   = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v, i64 0, i64 %w64a
  store float %wmax, ptr addrspace(3) %pm, align 4
  br label %syn_m

syn_m:
  call void @wg_barrier()
  %amax  = call float @lds_max8()
  %sc    = fmul float %amax, 0x3F80204080000000
  %pos   = fcmp ogt float %amax, 0.0
  %inv0  = fdiv float 127.0, %amax
  %inv   = select i1 %pos, float %inv0, float 0.0
  %qf    = fmul float %v, %inv
  %qr    = call float @llvm.rint.f32(float %qf)
  %qc1   = call float @llvm.maxnum.f32(float %qr, float -127.0)
  %qc2   = call float @llvm.minnum.f32(float %qc1, float 127.0)
  %qi32  = fptosi float %qc2 to i32
  %qi8   = trunc i32 %qi32 to i8
  %xi_o  = call i64 @x16_i8_off(i32 %b, i32 %blk, i32 %nblk, i32 %tid)
  %pi8   = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %xi_o
  store i8 %qi8, ptr addrspace(1) %pi8, align 1

  %qf_q  = sitofp i32 %qi32 to float
  %v_q   = fmul float %qf_q, %sc
  %wsum  = call float @w32_sum(float %v_q)
  br i1 %is0, label %st_w, label %syn

st_w:
  %w64 = zext i32 %wave to i64
  %pl  = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 %w64
  store float %wsum, ptr addrspace(3) %pl, align 4
  br label %syn

syn:
  call void @wg_barrier()
  %is_t0 = icmp eq i32 %tid, 0
  br i1 %is_t0, label %st_sum, label %exit

st_sum:
  %tot   = call float @lds_sum8()
  %xs_o  = call i64 @x16_sc_off(i32 %b, i32 %blk, i32 %nblk)
  %psc   = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs_o
  store float %sc, ptr addrspace(1) %psc, align 4
  %ps2   = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %xs_o
  store float %tot, ptr addrspace(1) %ps2, align 4
  br label %exit

exit:
  ret void
}

; 15. glim_df_swa_attn_w32 — Fused 2-Head/WG DFlash-2 SWA FlashAttention + Direct Q8_256 Quantization (ZERO df_ao DRAM R/W!)
define amdgpu_kernel void @glim_df_swa_attn_w32(
    ptr addrspace(1) noalias readonly %q_blk,
    ptr addrspace(1) noalias readonly %k_blk,
    ptr addrspace(1) noalias readonly %v_blk,
    ptr addrspace(1) noalias readonly %ctx_k,
    ptr addrspace(1) noalias readonly %ctx_v,
    ptr addrspace(1) noalias writeonly %x_i8,
    ptr addrspace(1) noalias writeonly %x_sc,
    ptr addrspace(1) noalias writeonly %x_sum256,
    i32 %ctx_len, i32 %anchor_pos, i32 %B, i32 %n_q, i32 %n_kv, i32 %qkv_stride) #1 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %nblk = lshr i32 %n_q, 1
  %b    = udiv i32 %gid, %nblk
  %blk  = urem i32 %gid, %nblk
  %h0   = shl i32 %blk, 1
  %h    = add i32 %h0, %wave
  %ok   = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %exit

work:
  %gqa  = udiv i32 %n_q, %n_kv
  %kvh  = udiv i32 %h, %gqa
  %qpos = add i32 %anchor_pos, %b
  %gt_w = icmp ugt i32 %qpos, 2047
  %sw_s = sub i32 %qpos, 2047
  %c_st = select i1 %gt_w, i32 %sw_s, i32 0

  %b64   = zext i32 %b to i64
  %nq64  = zext i32 %n_q to i64
  %nkv64 = zext i32 %n_kv to i64
  %h64   = zext i32 %h to i64
  %kvh64 = zext i32 %kvh to i64
  %has_s = icmp ne i32 %qkv_stride, 0
  %qs64  = zext i32 %qkv_stride to i64
  %ost   = shl i64 %nq64, 7
  %kst0  = shl i64 %nkv64, 7
  %qst   = select i1 %has_s, i64 %qs64, i64 %ost
  %kst   = select i1 %has_s, i64 %qs64, i64 %kst0
  %q_rb  = mul i64 %b64, %qst
  %h_off = shl i64 %h64, 7
  %l4    = shl i32 %lane, 2
  %l4_64 = zext i32 %l4 to i64
  %q_h   = add i64 %q_rb, %h_off
  %q_l   = add i64 %q_h, %l4_64
  %pq    = getelementptr inbounds float, ptr addrspace(1) %q_blk, i64 %q_l
  %qv    = load <4 x float>, ptr addrspace(1) %pq, align 16
  %q0    = extractelement <4 x float> %qv, i32 0
  %q1    = extractelement <4 x float> %qv, i32 1
  %q2    = extractelement <4 x float> %qv, i32 2
  %q3    = extractelement <4 x float> %qv, i32 3

  %has_c = icmp ult i32 %c_st, %ctx_len
  br i1 %has_c, label %cloop, label %bloop_entry

cloop:
  %cp  = phi i32   [ %c_st, %work ], [ %cp_n, %cloop ]
  %mc  = phi float [ -1.0e30, %work ], [ %mc_n, %cloop ]
  %lc  = phi float [ 0.0, %work ], [ %lc_n, %cloop ]
  %co0 = phi float [ 0.0, %work ], [ %co0_n, %cloop ]
  %co1 = phi float [ 0.0, %work ], [ %co1_n, %cloop ]
  %co2 = phi float [ 0.0, %work ], [ %co2_n, %cloop ]
  %co3 = phi float [ 0.0, %work ], [ %co3_n, %cloop ]

  %sl     = and i32 %cp, 2047
  %slot64 = zext i32 %sl to i64
  %kvr    = mul i64 %slot64, %nkv64
  %kv_hi  = add i64 %kvr, %kvh64
  %kv_sh  = shl i64 %kv_hi, 7
  %kv_off = add i64 %kv_sh, %l4_64

  %pk  = getelementptr inbounds half, ptr addrspace(1) %ctx_k, i64 %kv_off
  %kh  = load <4 x half>, ptr addrspace(1) %pk, align 8
  %kf  = fpext <4 x half> %kh to <4 x float>
  %kf0 = extractelement <4 x float> %kf, i32 0
  %kf1 = extractelement <4 x float> %kf, i32 1
  %kf2 = extractelement <4 x float> %kf, i32 2
  %kf3 = extractelement <4 x float> %kf, i32 3
  %d0  = fmul float %q0, %kf0
  %d1  = call float @llvm.fma.f32(float %q1, float %kf1, float %d0)
  %d2  = call float @llvm.fma.f32(float %q2, float %kf2, float %d1)
  %d3  = call float @llvm.fma.f32(float %q3, float %kf3, float %d2)
  %dot = call float @w32_sum(float %d3)
  %sc  = fmul float %dot, 0x3FB6A09E60000000

  %mc_n = call float @llvm.maxnum.f32(float %mc, float %sc)
  %dm   = fsub float %mc, %mc_n
  %ds   = fsub float %sc, %mc_n
  %alp  = call float @exp_f32(float %dm)
  %wc   = call float @exp_f32(float %ds)
  %lc_n = call float @llvm.fma.f32(float %lc, float %alp, float %wc)

  %pv  = getelementptr inbounds half, ptr addrspace(1) %ctx_v, i64 %kv_off
  %vh  = load <4 x half>, ptr addrspace(1) %pv, align 8
  %vf  = fpext <4 x half> %vh to <4 x float>
  %vf0 = extractelement <4 x float> %vf, i32 0
  %vf1 = extractelement <4 x float> %vf, i32 1
  %vf2 = extractelement <4 x float> %vf, i32 2
  %vf3 = extractelement <4 x float> %vf, i32 3
  %ca0 = fmul float %co0, %alp
  %ca1 = fmul float %co1, %alp
  %ca2 = fmul float %co2, %alp
  %ca3 = fmul float %co3, %alp
  %co0_n = call float @llvm.fma.f32(float %wc, float %vf0, float %ca0)
  %co1_n = call float @llvm.fma.f32(float %wc, float %vf1, float %ca1)
  %co2_n = call float @llvm.fma.f32(float %wc, float %vf2, float %ca2)
  %co3_n = call float @llvm.fma.f32(float %wc, float %vf3, float %ca3)

  %cp_n = add i32 %cp, 1
  %mc_m = icmp ult i32 %cp_n, %ctx_len
  br i1 %mc_m, label %cloop, label %bloop_entry

bloop_entry:
  %m_init  = phi float [ -1.0e30, %work ], [ %mc_n, %cloop ]
  %l_init  = phi float [ 0.0, %work ],     [ %lc_n, %cloop ]
  %o0_init = phi float [ 0.0, %work ],     [ %co0_n, %cloop ]
  %o1_init = phi float [ 0.0, %work ],     [ %co1_n, %cloop ]
  %o2_init = phi float [ 0.0, %work ],     [ %co2_n, %cloop ]
  %o3_init = phi float [ 0.0, %work ],     [ %co3_n, %cloop ]
  br label %bloop

bloop:
  %bp  = phi i32   [ 0, %bloop_entry ], [ %bp_n, %bloop ]
  %mb  = phi float [ %m_init, %bloop_entry ], [ %mb_n, %bloop ]
  %lb  = phi float [ %l_init, %bloop_entry ], [ %lb_n, %bloop ]
  %bo0 = phi float [ %o0_init, %bloop_entry ], [ %bo0_n, %bloop ]
  %bo1 = phi float [ %o1_init, %bloop_entry ], [ %bo1_n, %bloop ]
  %bo2 = phi float [ %o2_init, %bloop_entry ], [ %bo2_n, %bloop ]
  %bo3 = phi float [ %o3_init, %bloop_entry ], [ %bo3_n, %bloop ]

  %bp64   = zext i32 %bp to i64
  %bkr    = mul i64 %bp64, %kst
  %kvh_o  = shl i64 %kvh64, 7
  %bk_hi  = add i64 %bkr, %kvh_o
  %bk_off = add i64 %bk_hi, %l4_64
  %pbk    = getelementptr inbounds float, ptr addrspace(1) %k_blk, i64 %bk_off
  %bkf    = load <4 x float>, ptr addrspace(1) %pbk, align 16
  %bk0    = extractelement <4 x float> %bkf, i32 0
  %bk1    = extractelement <4 x float> %bkf, i32 1
  %bk2    = extractelement <4 x float> %bkf, i32 2
  %bk3    = extractelement <4 x float> %bkf, i32 3
  %bd0    = fmul float %q0, %bk0
  %bd1    = call float @llvm.fma.f32(float %q1, float %bk1, float %bd0)
  %bd2    = call float @llvm.fma.f32(float %q2, float %bk2, float %bd1)
  %bd3    = call float @llvm.fma.f32(float %q3, float %bk3, float %bd2)
  %bdot   = call float @w32_sum(float %bd3)
  %bsc    = fmul float %bdot, 0x3FB6A09E60000000

  %mb_n = call float @llvm.maxnum.f32(float %mb, float %bsc)
  %bdm  = fsub float %mb, %mb_n
  %bds  = fsub float %bsc, %mb_n
  %balp = call float @exp_f32(float %bdm)
  %bwc  = call float @exp_f32(float %bds)
  %lb_n = call float @llvm.fma.f32(float %lb, float %balp, float %bwc)

  %pbv  = getelementptr inbounds float, ptr addrspace(1) %v_blk, i64 %bk_off
  %bvf  = load <4 x float>, ptr addrspace(1) %pbv, align 16
  %bv0  = extractelement <4 x float> %bvf, i32 0
  %bv1  = extractelement <4 x float> %bvf, i32 1
  %bv2  = extractelement <4 x float> %bvf, i32 2
  %bv3  = extractelement <4 x float> %bvf, i32 3
  %ba0  = fmul float %bo0, %balp
  %ba1  = fmul float %bo1, %balp
  %ba2  = fmul float %bo2, %balp
  %ba3  = fmul float %bo3, %balp
  %bo0_n = call float @llvm.fma.f32(float %bwc, float %bv0, float %ba0)
  %bo1_n = call float @llvm.fma.f32(float %bwc, float %bv1, float %ba1)
  %bo2_n = call float @llvm.fma.f32(float %bwc, float %bv2, float %ba2)
  %bo3_n = call float @llvm.fma.f32(float %bwc, float %bv3, float %ba3)

  %bp_n = add i32 %bp, 1
  %mb_m = icmp ult i32 %bp_n, %B
  br i1 %mb_m, label %bloop, label %finish

finish:
  %invl = fdiv float 1.0, %lb_n
  %r0   = fmul float %bo0_n, %invl
  %r1   = fmul float %bo1_n, %invl
  %r2   = fmul float %bo2_n, %invl
  %r3   = fmul float %bo3_n, %invl

  %a0   = call float @llvm.fabs.f32(float %r0)
  %a1   = call float @llvm.fabs.f32(float %r1)
  %a2   = call float @llvm.fabs.f32(float %r2)
  %a3   = call float @llvm.fabs.f32(float %r3)
  %m01  = call float @llvm.maxnum.f32(float %a0, float %a1)
  %m23  = call float @llvm.maxnum.f32(float %a2, float %a3)
  %mloc = call float @llvm.maxnum.f32(float %m01, float %m23)
  %wmax = call float @w32_max(float %mloc)
  %is0  = icmp eq i32 %lane, 0
  %w64  = zext i32 %wave to i64
  br i1 %is0, label %st_m, label %syn_m

st_m:
  %pm = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v, i64 0, i64 %w64
  store float %wmax, ptr addrspace(3) %pm, align 4
  br label %syn_m

syn_m:
  call void @wg_barrier()
  %lm0   = load float, ptr addrspace(3) @lds_am_v, align 16
  %lm1   = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i64 0, i64 1), align 4
  %amax  = call float @llvm.maxnum.f32(float %lm0, float %lm1)
  %qsc   = fmul float %amax, 0x3F80204080000000
  %pos_m = fcmp ogt float %amax, 0.0
  %inv0  = fdiv float 127.0, %amax
  %invq  = select i1 %pos_m, float %inv0, float 0.0

  %qf0 = fmul float %r0, %invq
  %qr0 = call float @llvm.rint.f32(float %qf0)
  %qc0 = call float @llvm.minnum.f32(float %qr0, float 127.0)
  %qd0 = call float @llvm.maxnum.f32(float %qc0, float -127.0)
  %qi0 = fptosi float %qd0 to i32

  %qf1 = fmul float %r1, %invq
  %qr1 = call float @llvm.rint.f32(float %qf1)
  %qc1 = call float @llvm.minnum.f32(float %qr1, float 127.0)
  %qd1 = call float @llvm.maxnum.f32(float %qc1, float -127.0)
  %qi1 = fptosi float %qd1 to i32

  %qf2 = fmul float %r2, %invq
  %qr2 = call float @llvm.rint.f32(float %qf2)
  %qc2 = call float @llvm.minnum.f32(float %qr2, float 127.0)
  %qd2 = call float @llvm.maxnum.f32(float %qc2, float -127.0)
  %qi2 = fptosi float %qd2 to i32

  %qf3 = fmul float %r3, %invq
  %qr3 = call float @llvm.rint.f32(float %qf3)
  %qc3 = call float @llvm.minnum.f32(float %qr3, float 127.0)
  %qd3 = call float @llvm.maxnum.f32(float %qc3, float -127.0)
  %qi3 = fptosi float %qd3 to i32

  %b0m   = and i32 %qi0, 255
  %b1m   = and i32 %qi1, 255
  %b2m   = and i32 %qi2, 255
  %b3m   = and i32 %qi3, 255
  %b1s   = shl i32 %b1m, 8
  %b2s   = shl i32 %b2m, 16
  %b3s   = shl i32 %b3m, 24
  %p01   = or i32 %b0m, %b1s
  %p23   = or i32 %b2s, %b3s
  %pack  = or i32 %p01, %p23
  %w128i = shl i32 %wave, 7
  %k256  = add i32 %w128i, %l4
  %xi_o  = call i64 @x16_i8_off(i32 %b, i32 %blk, i32 %nblk, i32 %k256)
  %pi8   = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %xi_o
  store i32 %pack, ptr addrspace(1) %pi8, align 4

  %qf0q  = sitofp i32 %qi0 to float
  %qf1q  = sitofp i32 %qi1 to float
  %qf2q  = sitofp i32 %qi2 to float
  %qf3q  = sitofp i32 %qi3 to float
  %v0q   = fmul float %qf0q, %qsc
  %v1q   = fmul float %qf1q, %qsc
  %v2q   = fmul float %qf2q, %qsc
  %v3q   = fmul float %qf3q, %qsc
  %s01q  = fadd float %v0q, %v1q
  %s23q  = fadd float %v2q, %v3q
  %s4q   = fadd float %s01q, %s23q
  %wsum  = call float @w32_sum(float %s4q)
  br i1 %is0, label %st_w, label %syn_w

st_w:
  %pl = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 %w64
  store float %wsum, ptr addrspace(3) %pl, align 4
  br label %syn_w

syn_w:
  call void @wg_barrier()
  %ist0 = icmp eq i32 %tid, 0
  br i1 %ist0, label %st_blk, label %exit

st_blk:
  %ls0  = load float, ptr addrspace(3) @lds_red8, align 16
  %ls1  = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 1), align 4
  %btot = fadd float %ls0, %ls1
  %xs_o = call i64 @x16_sc_off(i32 %b, i32 %blk, i32 %nblk)
  %psc  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs_o
  store float %qsc, ptr addrspace(1) %psc, align 4
  %ps2  = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %xs_o
  store float %btot, ptr addrspace(1) %ps2, align 4
  br label %exit

exit:
  ret void
}

; 16. glim_df_topk16_s1_w32 & glim_df_topk16_s2_w32
define amdgpu_kernel void @glim_df_topk16_s1_w32(
    ptr addrspace(1) noalias readonly %logits,
    ptr addrspace(1) noalias writeonly %out_v,
    ptr addrspace(1) noalias writeonly %out_i,
    i32 %V, i32 %B) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %b    = lshr i32 %gid, 5
  %part = and i32 %gid, 31
  %ok   = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %exit

work:
  %b64   = zext i32 %b to i64
  %V64   = zext i32 %V to i64
  %boff  = mul i64 %b64, %V64
  %pl    = getelementptr inbounds float, ptr addrspace(1) %logits, i64 %boff
  %V4    = lshr i32 %V, 2
  %v4p   = add i32 %V4, 31
  %ch4   = lshr i32 %v4p, 5
  %p_st  = mul i32 %part, %ch4
  %p_e0  = add i32 %p_st, %ch4
  %p_end = call i32 @llvm.umin.i32(i32 %p_e0, i32 %V4)
  %i_st  = add i32 %p_st, %lane
  br label %scan

scan:
  %i   = phi i32   [ %i_st,   %work ], [ %i_n,  %sb ]
  %v0  = phi float [ -1.0e30, %work ], [ %v0_3, %sb ]
  %i0  = phi i32   [ 0,       %work ], [ %i0_3, %sb ]
  %v1  = phi float [ -1.0e30, %work ], [ %v1_3, %sb ]
  %i1  = phi i32   [ 0,       %work ], [ %i1_3, %sb ]
  %inb = icmp ult i32 %i, %p_end
  br i1 %inb, label %sb, label %extract

sb:
  %idx0 = shl i32 %i, 2
  %i64  = zext i32 %idx0 to i64
  %p    = getelementptr inbounds float, ptr addrspace(1) %pl, i64 %i64
  %vv   = load <4 x float>, ptr addrspace(1) %p, align 16
  %e0   = extractelement <4 x float> %vv, i32 0
  %e1   = extractelement <4 x float> %vv, i32 1
  %e2   = extractelement <4 x float> %vv, i32 2
  %e3   = extractelement <4 x float> %vv, i32 3

  %g00  = fcmp ogt float %e0, %v0
  %g01  = fcmp ogt float %e0, %v1
  %t1v0 = select i1 %g01, float %e0, float %v1
  %t1i0 = select i1 %g01, i32 %idx0, i32 %i1
  %v1_0 = select i1 %g00, float %v0, float %t1v0
  %i1_0 = select i1 %g00, i32 %i0, i32 %t1i0
  %v0_0 = select i1 %g00, float %e0, float %v0
  %i0_0 = select i1 %g00, i32 %idx0, i32 %i0

  %idx1 = or i32 %idx0, 1
  %g10  = fcmp ogt float %e1, %v0_0
  %g11  = fcmp ogt float %e1, %v1_0
  %t1v1 = select i1 %g11, float %e1, float %v1_0
  %t1i1 = select i1 %g11, i32 %idx1, i32 %i1_0
  %v1_1 = select i1 %g10, float %v0_0, float %t1v1
  %i1_1 = select i1 %g10, i32 %i0_0, i32 %t1i1
  %v0_1 = select i1 %g10, float %e1, float %v0_0
  %i0_1 = select i1 %g10, i32 %idx1, i32 %i0_0

  %idx2 = or i32 %idx0, 2
  %g20  = fcmp ogt float %e2, %v0_1
  %g21  = fcmp ogt float %e2, %v1_1
  %t1v2 = select i1 %g21, float %e2, float %v1_1
  %t1i2 = select i1 %g21, i32 %idx2, i32 %i1_1
  %v1_2 = select i1 %g20, float %v0_1, float %t1v2
  %i1_2 = select i1 %g20, i32 %i0_1, i32 %t1i2
  %v0_2 = select i1 %g20, float %e2, float %v0_1
  %i0_2 = select i1 %g20, i32 %idx2, i32 %i0_1

  %idx3 = or i32 %idx0, 3
  %g30  = fcmp ogt float %e3, %v0_2
  %g31  = fcmp ogt float %e3, %v1_2
  %t1v3 = select i1 %g31, float %e3, float %v1_2
  %t1i3 = select i1 %g31, i32 %idx3, i32 %i1_2
  %v1_3 = select i1 %g30, float %v0_2, float %t1v3
  %i1_3 = select i1 %g30, i32 %i0_2, i32 %t1i3
  %v0_3 = select i1 %g30, float %e3, float %v0_2
  %i0_3 = select i1 %g30, i32 %idx3, i32 %i0_2

  %i_n  = add i32 %i, 32
  br label %scan

extract:
  %gid64 = zext i32 %gid to i64
  %ob    = shl i64 %gid64, 4
  %pv    = getelementptr inbounds float, ptr addrspace(1) %out_v, i64 %ob
  %pi    = getelementptr inbounds i32,   ptr addrspace(1) %out_i, i64 %ob
  br label %eloop

eloop:
  %k   = phi i32   [ 0,   %extract ], [ %k_n, %nxt_k ]
  %cv0 = phi float [ %v0, %extract ], [ %cv0_n, %nxt_k ]
  %ci0 = phi i32   [ %i0, %extract ], [ %ci0_n, %nxt_k ]
  %cv1 = phi float [ %v1, %extract ], [ %cv1_n, %nxt_k ]
  %ci1 = phi i32   [ %i1, %extract ], [ %ci1_n, %nxt_k ]

  %wm    = call float @w32_max(float %cv0)
  %eq    = fcmp oeq float %cv0, %wm
  %win_l = select i1 %eq, i32 %lane, i32 32
  %wl    = call i32 @w32_umin(i32 %win_l)
  %am_w  = icmp eq i32 %lane, %wl
  br i1 %am_w, label %wr_k, label %nxt_k

wr_k:
  %k64 = zext i32 %k to i64
  %pvk = getelementptr inbounds float, ptr addrspace(1) %pv, i64 %k64
  %pik = getelementptr inbounds i32,   ptr addrspace(1) %pi, i64 %k64
  store float %cv0, ptr addrspace(1) %pvk, align 4
  store i32   %ci0, ptr addrspace(1) %pik, align 4
  br label %nxt_k

nxt_k:
  %cv0_n = select i1 %am_w, float %cv1,    float %cv0
  %ci0_n = select i1 %am_w, i32   %ci1,    i32   %ci0
  %cv1_n = select i1 %am_w, float -1.0e30, float %cv1
  %ci1_n = select i1 %am_w, i32   0,       i32   %ci1
  %k_n   = add i32 %k, 1
  %mk    = icmp ult i32 %k_n, 16
  br i1 %mk, label %eloop, label %exit

exit:
  ret void
}

define amdgpu_kernel void @glim_df_topk16_s2_w32(
    ptr addrspace(1) noalias readonly %in_v,
    ptr addrspace(1) noalias readonly %in_i,
    ptr addrspace(1) noalias writeonly %out_v,
    ptr addrspace(1) noalias writeonly %out_i,
    i32 %B) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %b    = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok   = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %exit

work:
  %b64    = zext i32 %b to i64
  %l64    = zext i32 %lane to i64
  %b512   = shl i64 %b64, 9
  %l16    = shl i64 %l64, 4
  %p_base = add i64 %b512, %l16
  %pv_in  = getelementptr inbounds float, ptr addrspace(1) %in_v, i64 %p_base
  %pi_in  = getelementptr inbounds i32,   ptr addrspace(1) %in_i, i64 %p_base
  %ob     = shl i64 %b64, 4
  %pv_out = getelementptr inbounds float, ptr addrspace(1) %out_v, i64 %ob
  %pi_out = getelementptr inbounds i32,   ptr addrspace(1) %out_i, i64 %ob
  %init_v = load float, ptr addrspace(1) %pv_in, align 4
  %init_i = load i32,   ptr addrspace(1) %pi_in, align 4
  br label %mloop

mloop:
  %k   = phi i32   [ 0,       %work ], [ %k_n,   %mnxt ]
  %ptr = phi i32   [ 0,       %work ], [ %ptr_n, %mnxt ]
  %cv  = phi float [ %init_v, %work ], [ %cv_n,  %mnxt ]
  %ci  = phi i32   [ %init_i, %work ], [ %ci_n,  %mnxt ]

  %wm    = call float @w32_max(float %cv)
  %eq    = fcmp oeq float %cv, %wm
  %win_l = select i1 %eq, i32 %lane, i32 32
  %wl    = call i32 @w32_umin(i32 %win_l)
  %am_w  = icmp eq i32 %lane, %wl
  br i1 %am_w, label %do_win, label %mnxt

do_win:
  %k64 = zext i32 %k to i64
  %pvo = getelementptr inbounds float, ptr addrspace(1) %pv_out, i64 %k64
  %pio = getelementptr inbounds i32,   ptr addrspace(1) %pi_out, i64 %k64
  store float %cv, ptr addrspace(1) %pvo, align 4
  store i32   %ci, ptr addrspace(1) %pio, align 4
  %np    = add i32 %ptr, 1
  %has_m = icmp ult i32 %np, 16
  br i1 %has_m, label %ld_next, label %set_inf

ld_next:
  %np64 = zext i32 %np to i64
  %pvn  = getelementptr inbounds float, ptr addrspace(1) %pv_in, i64 %np64
  %pin  = getelementptr inbounds i32,   ptr addrspace(1) %pi_in, i64 %np64
  %nv   = load float, ptr addrspace(1) %pvn, align 4
  %ni   = load i32,   ptr addrspace(1) %pin, align 4
  br label %mnxt

set_inf:
  br label %mnxt

mnxt:
  %ptr_n = phi i32   [ %ptr, %mloop ], [ %np, %ld_next ], [ 16,      %set_inf ]
  %cv_n  = phi float [ %cv,  %mloop ], [ %nv, %ld_next ], [ -1.0e30, %set_inf ]
  %ci_n  = phi i32   [ %ci,  %mloop ], [ %ni, %ld_next ], [ 0,       %set_inf ]
  %k_n   = add i32 %k, 1
  %mk    = icmp ult i32 %k_n, 16
  br i1 %mk, label %mloop, label %exit

exit:
  ret void
}

; 22. glim_pack_bf16_w32 — GPU FP32 -> BF16 (RNE) wire packer for zero-CPU-touch TP=2 AllReduce!
; Grid: ((N + 1023) / 1024) * 256, WG: 256 (each thread packs 4 floats)
define amdgpu_kernel void @glim_pack_bf16_w32(
    ptr addrspace(1) noalias readonly %src,
    ptr addrspace(1) noalias writeonly %dst,
    i32 %N) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %wg  = call i32 @llvm.amdgcn.workgroup.id.x()
  %g   = shl i32 %wg, 8
  %gid = add i32 %g, %tid
  %idx = shl i32 %gid, 2
  %ok  = icmp ult i32 %idx, %N
  br i1 %ok, label %work, label %exit

work:
  %i64 = zext i32 %idx to i64
  %ps  = getelementptr inbounds float, ptr addrspace(1) %src, i64 %i64
  %v   = load <4 x float>, ptr addrspace(1) %ps, align 16
  %u   = bitcast <4 x float> %v to <4 x i32>
  %s16 = lshr <4 x i32> %u, <i32 16, i32 16, i32 16, i32 16>
  %lsb = and  <4 x i32> %s16, <i32 1, i32 1, i32 1, i32 1>
  %r0  = add  <4 x i32> %u, <i32 32767, i32 32767, i32 32767, i32 32767>
  %r1  = add  <4 x i32> %r0, %lsb
  %hi  = lshr <4 x i32> %r1, <i32 16, i32 16, i32 16, i32 16>
  %h4  = trunc <4 x i32> %hi to <4 x i16>
  %pd  = getelementptr inbounds i16, ptr addrspace(1) %dst, i64 %i64
  store <4 x i16> %h4, ptr addrspace(1) %pd, align 8
  br label %exit

exit:
  ret void
}

; 23. glim_unpack_bf16_sum_w32 — GPU BF16+BF16 -> FP32 wire unpacker for TP=2 AllReduce!
; Grid: ((N + 1023) / 1024) * 256, WG: 256
define amdgpu_kernel void @glim_unpack_bf16_sum_w32(
    ptr addrspace(1) noalias readonly %tx,
    ptr addrspace(1) noalias readonly %rx,
    ptr addrspace(1) noalias writeonly %dst,
    i32 %N) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %wg  = call i32 @llvm.amdgcn.workgroup.id.x()
  %g   = shl i32 %wg, 8
  %gid = add i32 %g, %tid
  %idx = shl i32 %gid, 2
  %ok  = icmp ult i32 %idx, %N
  br i1 %ok, label %work, label %exit

work:
  %i64 = zext i32 %idx to i64
  %pa  = getelementptr inbounds i16, ptr addrspace(1) %tx, i64 %i64
  %pb  = getelementptr inbounds i16, ptr addrspace(1) %rx, i64 %i64
  %ha  = load <4 x i16>, ptr addrspace(1) %pa, align 8
  %hb  = load <4 x i16>, ptr addrspace(1) %pb, align 8
  %za  = zext <4 x i16> %ha to <4 x i32>
  %zb  = zext <4 x i16> %hb to <4 x i32>
  %sa  = shl  <4 x i32> %za, <i32 16, i32 16, i32 16, i32 16>
  %sb  = shl  <4 x i32> %zb, <i32 16, i32 16, i32 16, i32 16>
  %fa  = bitcast <4 x i32> %sa to <4 x float>
  %fb  = bitcast <4 x i32> %sb to <4 x float>
  %sum = fadd <4 x float> %fa, %fb
  %pd  = getelementptr inbounds float, ptr addrspace(1) %dst, i64 %i64
  store <4 x float> %sum, ptr addrspace(1) %pd, align 16
  br label %exit

exit:
  ret void
}

; 24. glim_postnorm_add_bf16_rmsnorm_quant_w32 — Fused GPU BF16+BF16 AllReduce + PostNorm + Resid + Tap + NextRMSNorm + Barrier-Free Q8_256!
; Grid: B * 256, WG: 256
define amdgpu_kernel void @glim_postnorm_add_bf16_rmsnorm_quant_w32(
    ptr addrspace(1) noalias readonly %sub_tx,
    ptr addrspace(1) noalias readonly %sub_rx,
    ptr addrspace(1) noalias readonly %w_post,
    ptr addrspace(1) %resid,
    ptr addrspace(1) noalias readonly %w_next,
    ptr addrspace(1) noalias writeonly %x_i8,
    ptr addrspace(1) noalias writeonly %x_sc,
    ptr addrspace(1) noalias writeonly %x_sum256,
    ptr addrspace(1) %dst_taps,
    i32 %D, i32 %B, float %eps_post, float %eps_next, i32 %tap_idx, i32 %n_taps) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %b   = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok  = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %exit

work:
  %wave   = lshr i32 %tid, 5
  %lane   = and i32 %tid, 31
  %b64    = zext i32 %b to i64
  %D64    = zext i32 %D to i64
  %base   = mul i64 %b64, %D64
  %ptx    = getelementptr inbounds i16,   ptr addrspace(1) %sub_tx, i64 %base
  %prx    = getelementptr inbounds i16,   ptr addrspace(1) %sub_rx, i64 %base
  %pr     = getelementptr inbounds float, ptr addrspace(1) %resid,  i64 %base
  %nblk   = lshr i32 %D, 8
  %is0    = icmp eq i32 %lane, 0
  %w64    = zext i32 %wave to i64
  %do_tap = icmp ne i32 %n_taps, 0
  %bnt    = mul i32 %b, %n_taps
  %tslot  = add i32 %bnt, %tap_idx
  %tsl64  = zext i32 %tslot to i64
  %toff   = mul i64 %tsl64, %D64
  %ptap   = getelementptr inbounds float, ptr addrspace(1) %dst_taps, i64 %toff
  br label %l1

l1:
  %i    = phi i32 [ %tid, %work ], [ %i_n, %l1 ]
  %ss   = phi float [ 0.0, %work ], [ %ss_n, %l1 ]
  %i64  = zext i32 %i to i64
  %pa1  = getelementptr inbounds i16, ptr addrspace(1) %ptx, i64 %i64
  %pb1  = getelementptr inbounds i16, ptr addrspace(1) %prx, i64 %i64
  %ha1  = load i16, ptr addrspace(1) %pa1, align 2
  %hb1  = load i16, ptr addrspace(1) %pb1, align 2
  %fa1  = call float @bf16_to_f32(i16 %ha1)
  %fb1  = call float @bf16_to_f32(i16 %hb1)
  %v    = fadd float %fa1, %fb1
  %ss_n = call float @llvm.fma.f32(float %v, float %v, float %ss)
  %i_n  = add i32 %i, 256
  %m1   = icmp ult i32 %i_n, %D
  br i1 %m1, label %l1, label %red1

red1:
  %ws1 = call float @w32_sum(float %ss_n)
  br i1 %is0, label %st1, label %syn1

st1:
  %pl1 = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 %w64
  store float %ws1, ptr addrspace(3) %pl1, align 4
  br label %syn1

syn1:
  call void @wg_barrier()
  %tot1 = call float @lds_sum8()
  %Df   = uitofp i32 %D to float
  %ms1  = fdiv float %tot1, %Df
  %mse1 = fadd float %ms1, %eps_post
  %sq1  = call float @llvm.sqrt.f32(float %mse1)
  %inv1 = fdiv float 1.0, %sq1
  br label %l2

l2:
  %j    = phi i32 [ %tid, %syn1 ], [ %j_n, %l2_next ]
  %ss2  = phi float [ 0.0, %syn1 ], [ %ss2_n, %l2_next ]
  %j64  = zext i32 %j to i64
  %pa2  = getelementptr inbounds i16,   ptr addrspace(1) %ptx,    i64 %j64
  %pb2  = getelementptr inbounds i16,   ptr addrspace(1) %prx,    i64 %j64
  %pjw  = getelementptr inbounds float, ptr addrspace(1) %w_post, i64 %j64
  %pjr  = getelementptr inbounds float, ptr addrspace(1) %pr,     i64 %j64
  %ha2  = load i16, ptr addrspace(1) %pa2, align 2
  %hb2  = load i16, ptr addrspace(1) %pb2, align 2
  %fa2  = call float @bf16_to_f32(i16 %ha2)
  %fb2  = call float @bf16_to_f32(i16 %hb2)
  %vs   = fadd float %fa2, %fb2
  %vw   = load float, ptr addrspace(1) %pjw, align 4
  %vr   = load float, ptr addrspace(1) %pjr, align 4
  %sc1  = fmul float %vs, %inv1
  %nw   = call float @llvm.fma.f32(float %sc1, float %vw, float %vr)
  store float %nw, ptr addrspace(1) %pjr, align 4
  br i1 %do_tap, label %wr_tap, label %l2_next

wr_tap:
  %pjt  = getelementptr inbounds float, ptr addrspace(1) %ptap, i64 %j64
  store float %nw, ptr addrspace(1) %pjt, align 4
  br label %l2_next

l2_next:
  %ss2_n = call float @llvm.fma.f32(float %nw, float %nw, float %ss2)
  %j_n   = add i32 %j, 256
  %m2    = icmp ult i32 %j_n, %D
  br i1 %m2, label %l2, label %red2

red2:
  %ws2 = call float @w32_sum(float %ss2_n)
  call void @wg_barrier()
  br i1 %is0, label %st2, label %syn2

st2:
  %pl2 = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 %w64
  store float %ws2, ptr addrspace(3) %pl2, align 4
  br label %syn2

syn2:
  call void @wg_barrier()
  %tot2  = call float @lds_sum8()
  %ms2   = fdiv float %tot2, %Df
  %mse2  = fadd float %ms2, %eps_next
  %sq2   = call float @llvm.sqrt.f32(float %mse2)
  %inv_r = fdiv float 1.0, %sq2
  %ir0   = insertelement <4 x float> undef, float %inv_r, i32 0
  %ir4   = shufflevector <4 x float> %ir0, <4 x float> undef, <4 x i32> zeroinitializer
  %l4    = shl nuw i32 %lane, 2
  %l4_64 = zext i32 %l4 to i64
  %l4B   = add nuw i32 %l4, 128
  %has_b = icmp ult i32 %wave, %nblk
  br i1 %has_b, label %bloop, label %exit

bloop:
  %blk   = phi i32 [ %wave, %syn2 ], [ %blk_n, %bnext ]
  %blk64 = zext i32 %blk to i64
  %boff  = shl nuw i64 %blk64, 8
  %idxA  = add nuw i64 %boff, %l4_64
  %idxB  = add nuw i64 %idxA, 128
  %pjxA  = getelementptr inbounds float, ptr addrspace(1) %pr,     i64 %idxA
  %pjxB  = getelementptr inbounds float, ptr addrspace(1) %pr,     i64 %idxB
  %pjwA  = getelementptr inbounds float, ptr addrspace(1) %w_next, i64 %idxA
  %pjwB  = getelementptr inbounds float, ptr addrspace(1) %w_next, i64 %idxB
  %vxA   = load <4 x float>, ptr addrspace(1) %pjxA, align 16
  %vxB   = load <4 x float>, ptr addrspace(1) %pjxB, align 16
  %vwA   = load <4 x float>, ptr addrspace(1) %pjwA, align 16
  %vwB   = load <4 x float>, ptr addrspace(1) %pjwB, align 16
  %s1A   = fmul <4 x float> %vxA, %ir4
  %s1B   = fmul <4 x float> %vxB, %ir4
  %nvA   = fmul <4 x float> %s1A, %vwA
  %nvB   = fmul <4 x float> %s1B, %vwB

  %nA0   = extractelement <4 x float> %nvA, i32 0
  %nA1   = extractelement <4 x float> %nvA, i32 1
  %nA2   = extractelement <4 x float> %nvA, i32 2
  %nA3   = extractelement <4 x float> %nvA, i32 3
  %nB0   = extractelement <4 x float> %nvB, i32 0
  %nB1   = extractelement <4 x float> %nvB, i32 1
  %nB2   = extractelement <4 x float> %nvB, i32 2
  %nB3   = extractelement <4 x float> %nvB, i32 3
  %aA0   = call float @llvm.fabs.f32(float %nA0)
  %aA1   = call float @llvm.fabs.f32(float %nA1)
  %aA2   = call float @llvm.fabs.f32(float %nA2)
  %aA3   = call float @llvm.fabs.f32(float %nA3)
  %aB0   = call float @llvm.fabs.f32(float %nB0)
  %aB1   = call float @llvm.fabs.f32(float %nB1)
  %aB2   = call float @llvm.fabs.f32(float %nB2)
  %aB3   = call float @llvm.fabs.f32(float %nB3)
  %mA01  = call float @llvm.maxnum.f32(float %aA0, float %aA1)
  %mA23  = call float @llvm.maxnum.f32(float %aA2, float %aA3)
  %mB01  = call float @llvm.maxnum.f32(float %aB0, float %aB1)
  %mB23  = call float @llvm.maxnum.f32(float %aB2, float %aB3)
  %mA    = call float @llvm.maxnum.f32(float %mA01, float %mA23)
  %mB    = call float @llvm.maxnum.f32(float %mB01, float %mB23)
  %mloc  = call float @llvm.maxnum.f32(float %mA, float %mB)
  %amax  = call float @w32_max(float %mloc)
  %sc    = fmul float %amax, 0x3F80204080000000
  %pos   = fcmp ogt float %amax, 0.0
  %inv0  = fdiv float 127.0, %amax
  %invq  = select i1 %pos, float %inv0, float 0.0

  %qfA0 = fmul float %nA0, %invq
  %qrA0 = call float @llvm.rint.f32(float %qfA0)
  %qcA0 = call float @llvm.minnum.f32(float %qrA0, float 127.0)
  %qdA0 = call float @llvm.maxnum.f32(float %qcA0, float -127.0)
  %qiA0 = fptosi float %qdA0 to i32
  %qfA1 = fmul float %nA1, %invq
  %qrA1 = call float @llvm.rint.f32(float %qfA1)
  %qcA1 = call float @llvm.minnum.f32(float %qrA1, float 127.0)
  %qdA1 = call float @llvm.maxnum.f32(float %qcA1, float -127.0)
  %qiA1 = fptosi float %qdA1 to i32
  %qfA2 = fmul float %nA2, %invq
  %qrA2 = call float @llvm.rint.f32(float %qfA2)
  %qcA2 = call float @llvm.minnum.f32(float %qrA2, float 127.0)
  %qdA2 = call float @llvm.maxnum.f32(float %qcA2, float -127.0)
  %qiA2 = fptosi float %qdA2 to i32
  %qfA3 = fmul float %nA3, %invq
  %qrA3 = call float @llvm.rint.f32(float %qfA3)
  %qcA3 = call float @llvm.minnum.f32(float %qrA3, float 127.0)
  %qdA3 = call float @llvm.maxnum.f32(float %qcA3, float -127.0)
  %qiA3 = fptosi float %qdA3 to i32

  %qfB0 = fmul float %nB0, %invq
  %qrB0 = call float @llvm.rint.f32(float %qfB0)
  %qcB0 = call float @llvm.minnum.f32(float %qrB0, float 127.0)
  %qdB0 = call float @llvm.maxnum.f32(float %qcB0, float -127.0)
  %qiB0 = fptosi float %qdB0 to i32
  %qfB1 = fmul float %nB1, %invq
  %qrB1 = call float @llvm.rint.f32(float %qfB1)
  %qcB1 = call float @llvm.minnum.f32(float %qrB1, float 127.0)
  %qdB1 = call float @llvm.maxnum.f32(float %qcB1, float -127.0)
  %qiB1 = fptosi float %qdB1 to i32
  %qfB2 = fmul float %nB2, %invq
  %qrB2 = call float @llvm.rint.f32(float %qfB2)
  %qcB2 = call float @llvm.minnum.f32(float %qrB2, float 127.0)
  %qdB2 = call float @llvm.maxnum.f32(float %qcB2, float -127.0)
  %qiB2 = fptosi float %qdB2 to i32
  %qfB3 = fmul float %nB3, %invq
  %qrB3 = call float @llvm.rint.f32(float %qfB3)
  %qcB3 = call float @llvm.minnum.f32(float %qrB3, float 127.0)
  %qdB3 = call float @llvm.maxnum.f32(float %qcB3, float -127.0)
  %qiB3 = fptosi float %qdB3 to i32

  %bA0m  = and i32 %qiA0, 255
  %bA1m  = and i32 %qiA1, 255
  %bA2m  = and i32 %qiA2, 255
  %bA3m  = and i32 %qiA3, 255
  %bA1s  = shl i32 %bA1m, 8
  %bA2s  = shl i32 %bA2m, 16
  %bA3s  = shl i32 %bA3m, 24
  %pA01  = or i32 %bA0m, %bA1s
  %pA23  = or i32 %bA2s, %bA3s
  %packA = or i32 %pA01, %pA23
  %xiA_o = call i64 @x16_i8_off(i32 %b, i32 %blk, i32 %nblk, i32 %l4)
  %pi8A  = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %xiA_o
  store i32 %packA, ptr addrspace(1) %pi8A, align 4

  %bB0m  = and i32 %qiB0, 255
  %bB1m  = and i32 %qiB1, 255
  %bB2m  = and i32 %qiB2, 255
  %bB3m  = and i32 %qiB3, 255
  %bB1s  = shl i32 %bB1m, 8
  %bB2s  = shl i32 %bB2m, 16
  %bB3s  = shl i32 %bB3m, 24
  %pB01  = or i32 %bB0m, %bB1s
  %pB23  = or i32 %bB2s, %bB3s
  %packB = or i32 %pB01, %pB23
  %xiB_o = call i64 @x16_i8_off(i32 %b, i32 %blk, i32 %nblk, i32 %l4B)
  %pi8B  = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %xiB_o
  store i32 %packB, ptr addrspace(1) %pi8B, align 4

  %sA0f = sitofp i32 %qiA0 to float
  %sA1f = sitofp i32 %qiA1 to float
  %sA2f = sitofp i32 %qiA2 to float
  %sA3f = sitofp i32 %qiA3 to float
  %vA0q = fmul float %sA0f, %sc
  %vA1q = fmul float %sA1f, %sc
  %vA2q = fmul float %sA2f, %sc
  %vA3q = fmul float %sA3f, %sc
  %a01q = fadd float %vA0q, %vA1q
  %a23q = fadd float %vA2q, %vA3q
  %a4q  = fadd float %a01q, %a23q
  %sumA = call float @w32_sum(float %a4q)

  %sB0f = sitofp i32 %qiB0 to float
  %sB1f = sitofp i32 %qiB1 to float
  %sB2f = sitofp i32 %qiB2 to float
  %sB3f = sitofp i32 %qiB3 to float
  %vB0q = fmul float %sB0f, %sc
  %vB1q = fmul float %sB1f, %sc
  %vB2q = fmul float %sB2f, %sc
  %vB3q = fmul float %sB3f, %sc
  %b01q = fadd float %vB0q, %vB1q
  %b23q = fadd float %vB2q, %vB3q
  %b4q  = fadd float %b01q, %b23q
  %sumB = call float @w32_sum(float %b4q)

  %btot = fadd float %sumA, %sumB
  br i1 %is0, label %st_blk, label %bnext

st_blk:
  %xs_o = call i64 @x16_sc_off(i32 %b, i32 %blk, i32 %nblk)
  %psc  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs_o
  store float %sc, ptr addrspace(1) %psc, align 4
  %psu  = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %xs_o
  store float %btot, ptr addrspace(1) %psu, align 4
  br label %bnext

bnext:
  %blk_n = add nuw i32 %blk, 8
  %more  = icmp ult i32 %blk_n, %nblk
  br i1 %more, label %bloop, label %exit

exit:
  ret void
}

; 25. glim_pack_q8_32_w32 — Wave-owned GPU FP32 -> Q8_32 (1.125 B/elem, split [N i8][N/32 f32] in 1 contiguous buffer!)
; Grid: ((N + 255) / 256) * 256, WG: 256 (8 waves = 8 blocks of 32 elems, 0 LDS, 0 barriers!)
define amdgpu_kernel void @glim_pack_q8_32_w32(
    ptr addrspace(1) noalias readonly %src,
    ptr addrspace(1) noalias writeonly %dst,
    i32 %N) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %wg  = call i32 @llvm.amdgcn.workgroup.id.x()
  %g   = shl i32 %wg, 8
  %idx = add i32 %g, %tid
  %ok  = icmp ult i32 %idx, %N
  br i1 %ok, label %work, label %exit

work:
  %lane  = and i32 %tid, 31
  %i64   = zext i32 %idx to i64
  %N64   = zext i32 %N to i64
  %ps    = getelementptr inbounds float, ptr addrspace(1) %src, i64 %i64
  %v     = load float, ptr addrspace(1) %ps, align 4
  %av    = call float @llvm.fabs.f32(float %v)
  %amax  = call float @w32_max(float %av)
  %sc    = fmul float %amax, 0x3F80204080000000
  %pos   = fcmp ogt float %amax, 0.0
  %inv0  = fdiv float 127.0, %amax
  %inv   = select i1 %pos, float %inv0, float 0.0
  %qf    = fmul float %v, %inv
  %qr    = call float @llvm.rint.f32(float %qf)
  %qc    = call float @llvm.minnum.f32(float %qr, float 127.0)
  %qd    = call float @llvm.maxnum.f32(float %qc, float -127.0)
  %qi    = fptosi float %qd to i8
  %pq    = getelementptr inbounds i8, ptr addrspace(1) %dst, i64 %i64
  store i8 %qi, ptr addrspace(1) %pq, align 1
  %is0   = icmp eq i32 %lane, 0
  br i1 %is0, label %st_sc, label %exit

st_sc:
  %blk   = lshr i32 %idx, 5
  %blk64 = zext i32 %blk to i64
  %sc_b  = getelementptr inbounds i8, ptr addrspace(1) %dst, i64 %N64
  %psc   = getelementptr inbounds float, ptr addrspace(1) %sc_b, i64 %blk64
  store float %sc, ptr addrspace(1) %psc, align 4
  br label %exit

exit:
  ret void
}

; 26. glim_unpack_q8_32_sum_w32 — GPU Q8_32 + Q8_32 -> FP32 wire unpacker!
; Grid: ((N + 255) / 256) * 256, WG: 256
define amdgpu_kernel void @glim_unpack_q8_32_sum_w32(
    ptr addrspace(1) noalias readonly %tx,
    ptr addrspace(1) noalias readonly %rx,
    ptr addrspace(1) noalias writeonly %dst,
    i32 %N) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %wg  = call i32 @llvm.amdgcn.workgroup.id.x()
  %g   = shl i32 %wg, 8
  %idx = add i32 %g, %tid
  %ok  = icmp ult i32 %idx, %N
  br i1 %ok, label %work, label %exit

work:
  %i64   = zext i32 %idx to i64
  %N64   = zext i32 %N to i64
  %blk   = lshr i32 %idx, 5
  %blk64 = zext i32 %blk to i64
  %pa    = getelementptr inbounds i8, ptr addrspace(1) %tx, i64 %i64
  %pb    = getelementptr inbounds i8, ptr addrspace(1) %rx, i64 %i64
  %qa    = load i8, ptr addrspace(1) %pa, align 1
  %qb    = load i8, ptr addrspace(1) %pb, align 1
  %sa_b  = getelementptr inbounds i8, ptr addrspace(1) %tx, i64 %N64
  %sb_b  = getelementptr inbounds i8, ptr addrspace(1) %rx, i64 %N64
  %psa   = getelementptr inbounds float, ptr addrspace(1) %sa_b, i64 %blk64
  %psb   = getelementptr inbounds float, ptr addrspace(1) %sb_b, i64 %blk64
  %sa    = load float, ptr addrspace(1) %psa, align 4
  %sb    = load float, ptr addrspace(1) %psb, align 4
  %fa    = sitofp i8 %qa to float
  %fb    = sitofp i8 %qb to float
  %va    = fmul float %fa, %sa
  %sum   = call float @llvm.fma.f32(float %fb, float %sb, float %va)
  %pd    = getelementptr inbounds float, ptr addrspace(1) %dst, i64 %i64
  store float %sum, ptr addrspace(1) %pd, align 4
  br label %exit

exit:
  ret void
}

; 27. glim_postnorm_add_q8_32_rmsnorm_quant_w32 — Fused GPU Q8_32 AllReduce + PostNorm + Resid + Tap + NextRMSNorm + Barrier-Free Q8_256!
; Grid: B * 256, WG: 256
define amdgpu_kernel void @glim_postnorm_add_q8_32_rmsnorm_quant_w32(
    ptr addrspace(1) noalias readonly %sub_tx,
    ptr addrspace(1) noalias readonly %sub_rx,
    ptr addrspace(1) noalias readonly %w_post,
    ptr addrspace(1) %resid,
    ptr addrspace(1) noalias readonly %w_next,
    ptr addrspace(1) noalias writeonly %x_i8,
    ptr addrspace(1) noalias writeonly %x_sc,
    ptr addrspace(1) noalias writeonly %x_sum256,
    ptr addrspace(1) %dst_taps,
    i32 %D, i32 %B, float %eps_post, float %eps_next, i32 %tap_idx, i32 %n_taps) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %b   = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok  = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %exit

work:
  %wave   = lshr i32 %tid, 5
  %lane   = and i32 %tid, 31
  %b64    = zext i32 %b to i64
  %B64    = zext i32 %B to i64
  %D64    = zext i32 %D to i64
  %Ntot64 = mul i64 %B64, %D64
  %base   = mul i64 %b64, %D64
  %base_s = lshr i64 %base, 5
  %ptx_q  = getelementptr inbounds i8, ptr addrspace(1) %sub_tx, i64 %base
  %prx_q  = getelementptr inbounds i8, ptr addrspace(1) %sub_rx, i64 %base
  %tx_sb0 = getelementptr inbounds i8, ptr addrspace(1) %sub_tx, i64 %Ntot64
  %rx_sb0 = getelementptr inbounds i8, ptr addrspace(1) %sub_rx, i64 %Ntot64
  %ptx_s  = getelementptr inbounds float, ptr addrspace(1) %tx_sb0, i64 %base_s
  %prx_s  = getelementptr inbounds float, ptr addrspace(1) %rx_sb0, i64 %base_s
  %pr     = getelementptr inbounds float, ptr addrspace(1) %resid, i64 %base
  %nblk   = lshr i32 %D, 8
  %is0    = icmp eq i32 %lane, 0
  %w64    = zext i32 %wave to i64
  %do_tap = icmp ne i32 %n_taps, 0
  %bnt    = mul i32 %b, %n_taps
  %tslot  = add i32 %bnt, %tap_idx
  %tsl64  = zext i32 %tslot to i64
  %toff   = mul i64 %tsl64, %D64
  %ptap   = getelementptr inbounds float, ptr addrspace(1) %dst_taps, i64 %toff
  br label %l1

l1:
  %i    = phi i32 [ %tid, %work ], [ %i_n, %l1 ]
  %ss   = phi float [ 0.0, %work ], [ %ss_n, %l1 ]
  %i64  = zext i32 %i to i64
  %is32 = lshr i64 %i64, 5
  %pa1  = getelementptr inbounds i8, ptr addrspace(1) %ptx_q, i64 %i64
  %pb1  = getelementptr inbounds i8, ptr addrspace(1) %prx_q, i64 %i64
  %qa1  = load i8, ptr addrspace(1) %pa1, align 1
  %qb1  = load i8, ptr addrspace(1) %pb1, align 1
  %psa1 = getelementptr inbounds float, ptr addrspace(1) %ptx_s, i64 %is32
  %psb1 = getelementptr inbounds float, ptr addrspace(1) %prx_s, i64 %is32
  %sa1  = load float, ptr addrspace(1) %psa1, align 4
  %sb1  = load float, ptr addrspace(1) %psb1, align 4
  %fa1  = sitofp i8 %qa1 to float
  %fb1  = sitofp i8 %qb1 to float
  %va1  = fmul float %fa1, %sa1
  %v    = call float @llvm.fma.f32(float %fb1, float %sb1, float %va1)
  %ss_n = call float @llvm.fma.f32(float %v, float %v, float %ss)
  %i_n  = add i32 %i, 256
  %m1   = icmp ult i32 %i_n, %D
  br i1 %m1, label %l1, label %red1

red1:
  %ws1 = call float @w32_sum(float %ss_n)
  br i1 %is0, label %st1, label %syn1

st1:
  %pl1 = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 %w64
  store float %ws1, ptr addrspace(3) %pl1, align 4
  br label %syn1

syn1:
  call void @wg_barrier()
  %tot1 = call float @lds_sum8()
  %Df   = uitofp i32 %D to float
  %ms1  = fdiv float %tot1, %Df
  %mse1 = fadd float %ms1, %eps_post
  %sq1  = call float @llvm.sqrt.f32(float %mse1)
  %inv1 = fdiv float 1.0, %sq1
  br label %l2

l2:
  %j    = phi i32 [ %tid, %syn1 ], [ %j_n, %l2_next ]
  %ss2  = phi float [ 0.0, %syn1 ], [ %ss2_n, %l2_next ]
  %j64  = zext i32 %j to i64
  %js32 = lshr i64 %j64, 5
  %pa2  = getelementptr inbounds i8, ptr addrspace(1) %ptx_q, i64 %j64
  %pb2  = getelementptr inbounds i8, ptr addrspace(1) %prx_q, i64 %j64
  %qa2  = load i8, ptr addrspace(1) %pa2, align 1
  %qb2  = load i8, ptr addrspace(1) %pb2, align 1
  %psa2 = getelementptr inbounds float, ptr addrspace(1) %ptx_s, i64 %js32
  %psb2 = getelementptr inbounds float, ptr addrspace(1) %prx_s, i64 %js32
  %sa2  = load float, ptr addrspace(1) %psa2, align 4
  %sb2  = load float, ptr addrspace(1) %psb2, align 4
  %fa2  = sitofp i8 %qa2 to float
  %fb2  = sitofp i8 %qb2 to float
  %va2  = fmul float %fa2, %sa2
  %vs   = call float @llvm.fma.f32(float %fb2, float %sb2, float %va2)
  %pjw  = getelementptr inbounds float, ptr addrspace(1) %w_post, i64 %j64
  %pjr  = getelementptr inbounds float, ptr addrspace(1) %pr,     i64 %j64
  %vw   = load float, ptr addrspace(1) %pjw, align 4
  %vr   = load float, ptr addrspace(1) %pjr, align 4
  %sc1  = fmul float %vs, %inv1
  %nw   = call float @llvm.fma.f32(float %sc1, float %vw, float %vr)
  store float %nw, ptr addrspace(1) %pjr, align 4
  br i1 %do_tap, label %wr_tap, label %l2_next

wr_tap:
  %pjt  = getelementptr inbounds float, ptr addrspace(1) %ptap, i64 %j64
  store float %nw, ptr addrspace(1) %pjt, align 4
  br label %l2_next

l2_next:
  %ss2_n = call float @llvm.fma.f32(float %nw, float %nw, float %ss2)
  %j_n   = add i32 %j, 256
  %m2    = icmp ult i32 %j_n, %D
  br i1 %m2, label %l2, label %red2

red2:
  %ws2 = call float @w32_sum(float %ss2_n)
  call void @wg_barrier()
  br i1 %is0, label %st2, label %syn2

st2:
  %pl2 = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_red8, i64 0, i64 %w64
  store float %ws2, ptr addrspace(3) %pl2, align 4
  br label %syn2

syn2:
  call void @wg_barrier()
  %tot2  = call float @lds_sum8()
  %ms2   = fdiv float %tot2, %Df
  %mse2  = fadd float %ms2, %eps_next
  %sq2   = call float @llvm.sqrt.f32(float %mse2)
  %inv_r = fdiv float 1.0, %sq2
  %ir0   = insertelement <4 x float> undef, float %inv_r, i32 0
  %ir4   = shufflevector <4 x float> %ir0, <4 x float> undef, <4 x i32> zeroinitializer
  %l4    = shl nuw i32 %lane, 2
  %l4_64 = zext i32 %l4 to i64
  %l4B   = add nuw i32 %l4, 128
  %has_b = icmp ult i32 %wave, %nblk
  br i1 %has_b, label %bloop, label %exit

bloop:
  %blk   = phi i32 [ %wave, %syn2 ], [ %blk_n, %bnext ]
  %blk64 = zext i32 %blk to i64
  %boff  = shl nuw i64 %blk64, 8
  %idxA  = add nuw i64 %boff, %l4_64
  %idxB  = add nuw i64 %idxA, 128
  %pjxA  = getelementptr inbounds float, ptr addrspace(1) %pr,     i64 %idxA
  %pjxB  = getelementptr inbounds float, ptr addrspace(1) %pr,     i64 %idxB
  %pjwA  = getelementptr inbounds float, ptr addrspace(1) %w_next, i64 %idxA
  %pjwB  = getelementptr inbounds float, ptr addrspace(1) %w_next, i64 %idxB
  %vxA   = load <4 x float>, ptr addrspace(1) %pjxA, align 16
  %vxB   = load <4 x float>, ptr addrspace(1) %pjxB, align 16
  %vwA   = load <4 x float>, ptr addrspace(1) %pjwA, align 16
  %vwB   = load <4 x float>, ptr addrspace(1) %pjwB, align 16
  %s1A   = fmul <4 x float> %vxA, %ir4
  %s1B   = fmul <4 x float> %vxB, %ir4
  %nvA   = fmul <4 x float> %s1A, %vwA
  %nvB   = fmul <4 x float> %s1B, %vwB

  %nA0   = extractelement <4 x float> %nvA, i32 0
  %nA1   = extractelement <4 x float> %nvA, i32 1
  %nA2   = extractelement <4 x float> %nvA, i32 2
  %nA3   = extractelement <4 x float> %nvA, i32 3
  %nB0   = extractelement <4 x float> %nvB, i32 0
  %nB1   = extractelement <4 x float> %nvB, i32 1
  %nB2   = extractelement <4 x float> %nvB, i32 2
  %nB3   = extractelement <4 x float> %nvB, i32 3
  %aA0   = call float @llvm.fabs.f32(float %nA0)
  %aA1   = call float @llvm.fabs.f32(float %nA1)
  %aA2   = call float @llvm.fabs.f32(float %nA2)
  %aA3   = call float @llvm.fabs.f32(float %nA3)
  %aB0   = call float @llvm.fabs.f32(float %nB0)
  %aB1   = call float @llvm.fabs.f32(float %nB1)
  %aB2   = call float @llvm.fabs.f32(float %nB2)
  %aB3   = call float @llvm.fabs.f32(float %nB3)
  %mA01  = call float @llvm.maxnum.f32(float %aA0, float %aA1)
  %mA23  = call float @llvm.maxnum.f32(float %aA2, float %aA3)
  %mB01  = call float @llvm.maxnum.f32(float %aB0, float %aB1)
  %mB23  = call float @llvm.maxnum.f32(float %aB2, float %aB3)
  %mA    = call float @llvm.maxnum.f32(float %mA01, float %mA23)
  %mB    = call float @llvm.maxnum.f32(float %mB01, float %mB23)
  %mloc  = call float @llvm.maxnum.f32(float %mA, float %mB)
  %amax  = call float @w32_max(float %mloc)
  %sc    = fmul float %amax, 0x3F80204080000000
  %pos   = fcmp ogt float %amax, 0.0
  %inv0  = fdiv float 127.0, %amax
  %invq  = select i1 %pos, float %inv0, float 0.0

  %qfA0 = fmul float %nA0, %invq
  %qrA0 = call float @llvm.rint.f32(float %qfA0)
  %qcA0 = call float @llvm.minnum.f32(float %qrA0, float 127.0)
  %qdA0 = call float @llvm.maxnum.f32(float %qcA0, float -127.0)
  %qiA0 = fptosi float %qdA0 to i32
  %qfA1 = fmul float %nA1, %invq
  %qrA1 = call float @llvm.rint.f32(float %qfA1)
  %qcA1 = call float @llvm.minnum.f32(float %qrA1, float 127.0)
  %qdA1 = call float @llvm.maxnum.f32(float %qcA1, float -127.0)
  %qiA1 = fptosi float %qdA1 to i32
  %qfA2 = fmul float %nA2, %invq
  %qrA2 = call float @llvm.rint.f32(float %qfA2)
  %qcA2 = call float @llvm.minnum.f32(float %qrA2, float 127.0)
  %qdA2 = call float @llvm.maxnum.f32(float %qcA2, float -127.0)
  %qiA2 = fptosi float %qdA2 to i32
  %qfA3 = fmul float %nA3, %invq
  %qrA3 = call float @llvm.rint.f32(float %qfA3)
  %qcA3 = call float @llvm.minnum.f32(float %qrA3, float 127.0)
  %qdA3 = call float @llvm.maxnum.f32(float %qcA3, float -127.0)
  %qiA3 = fptosi float %qdA3 to i32

  %qfB0 = fmul float %nB0, %invq
  %qrB0 = call float @llvm.rint.f32(float %qfB0)
  %qcB0 = call float @llvm.minnum.f32(float %qrB0, float 127.0)
  %qdB0 = call float @llvm.maxnum.f32(float %qcB0, float -127.0)
  %qiB0 = fptosi float %qdB0 to i32
  %qfB1 = fmul float %nB1, %invq
  %qrB1 = call float @llvm.rint.f32(float %qfB1)
  %qcB1 = call float @llvm.minnum.f32(float %qrB1, float 127.0)
  %qdB1 = call float @llvm.maxnum.f32(float %qcB1, float -127.0)
  %qiB1 = fptosi float %qdB1 to i32
  %qfB2 = fmul float %nB2, %invq
  %qrB2 = call float @llvm.rint.f32(float %qfB2)
  %qcB2 = call float @llvm.minnum.f32(float %qrB2, float 127.0)
  %qdB2 = call float @llvm.maxnum.f32(float %qcB2, float -127.0)
  %qiB2 = fptosi float %qdB2 to i32
  %qfB3 = fmul float %nB3, %invq
  %qrB3 = call float @llvm.rint.f32(float %qfB3)
  %qcB3 = call float @llvm.minnum.f32(float %qrB3, float 127.0)
  %qdB3 = call float @llvm.maxnum.f32(float %qcB3, float -127.0)
  %qiB3 = fptosi float %qdB3 to i32

  %bA0m  = and i32 %qiA0, 255
  %bA1m  = and i32 %qiA1, 255
  %bA2m  = and i32 %qiA2, 255
  %bA3m  = and i32 %qiA3, 255
  %bA1s  = shl i32 %bA1m, 8
  %bA2s  = shl i32 %bA2m, 16
  %bA3s  = shl i32 %bA3m, 24
  %pA01  = or i32 %bA0m, %bA1s
  %pA23  = or i32 %bA2s, %bA3s
  %packA = or i32 %pA01, %pA23
  %xiA_o = call i64 @x16_i8_off(i32 %b, i32 %blk, i32 %nblk, i32 %l4)
  %pi8A  = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %xiA_o
  store i32 %packA, ptr addrspace(1) %pi8A, align 4

  %bB0m  = and i32 %qiB0, 255
  %bB1m  = and i32 %qiB1, 255
  %bB2m  = and i32 %qiB2, 255
  %bB3m  = and i32 %qiB3, 255
  %bB1s  = shl i32 %bB1m, 8
  %bB2s  = shl i32 %bB2m, 16
  %bB3s  = shl i32 %bB3m, 24
  %pB01  = or i32 %bB0m, %bB1s
  %pB23  = or i32 %bB2s, %bB3s
  %packB = or i32 %pB01, %pB23
  %xiB_o = call i64 @x16_i8_off(i32 %b, i32 %blk, i32 %nblk, i32 %l4B)
  %pi8B  = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %xiB_o
  store i32 %packB, ptr addrspace(1) %pi8B, align 4

  %sA0f = sitofp i32 %qiA0 to float
  %sA1f = sitofp i32 %qiA1 to float
  %sA2f = sitofp i32 %qiA2 to float
  %sA3f = sitofp i32 %qiA3 to float
  %vA0q = fmul float %sA0f, %sc
  %vA1q = fmul float %sA1f, %sc
  %vA2q = fmul float %sA2f, %sc
  %vA3q = fmul float %sA3f, %sc
  %a01q = fadd float %vA0q, %vA1q
  %a23q = fadd float %vA2q, %vA3q
  %a4q  = fadd float %a01q, %a23q
  %sumA = call float @w32_sum(float %a4q)

  %sB0f = sitofp i32 %qiB0 to float
  %sB1f = sitofp i32 %qiB1 to float
  %sB2f = sitofp i32 %qiB2 to float
  %sB3f = sitofp i32 %qiB3 to float
  %vB0q = fmul float %sB0f, %sc
  %vB1q = fmul float %sB1f, %sc
  %vB2q = fmul float %sB2f, %sc
  %vB3q = fmul float %sB3f, %sc
  %b01q = fadd float %vB0q, %vB1q
  %b23q = fadd float %vB2q, %vB3q
  %b4q  = fadd float %b01q, %b23q
  %sumB = call float @w32_sum(float %b4q)

  %btot = fadd float %sumA, %sumB
  br i1 %is0, label %st_blk, label %bnext

st_blk:
  %xs_o = call i64 @x16_sc_off(i32 %b, i32 %blk, i32 %nblk)
  %psc  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs_o
  store float %sc, ptr addrspace(1) %psc, align 4
  %psu  = getelementptr inbounds float, ptr addrspace(1) %x_sum256, i64 %xs_o
  store float %btot, ptr addrspace(1) %psu, align 4
  br label %bnext

bnext:
  %blk_n = add nuw i32 %blk, 8
  %more  = icmp ult i32 %blk_n, %nblk
  br i1 %more, label %bloop, label %exit

exit:
  ret void
}

declare i32 @llvm.amdgcn.workitem.id.x() #2
declare i32 @llvm.amdgcn.workgroup.id.x() #2
declare void @llvm.amdgcn.s.barrier() #3
declare void @llvm.amdgcn.sched.barrier(i32) #3
declare i32 @llvm.amdgcn.ds.swizzle(i32, i32) #3
declare i32 @llvm.amdgcn.ds.bpermute(i32, i32) #3
declare i32 @llvm.amdgcn.permlanex16(i32, i32, i32, i32, i1, i1) #3
declare i32 @llvm.amdgcn.sudot4(i1, i32, i1, i32, i32, i1) #2
declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1, <4 x i32>, i1, <4 x i32>, <8 x i32>, i1) #2
declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half>, <16 x half>, <8 x float>) #2
declare float @llvm.fma.f32(float, float, float) #2
declare float @llvm.fabs.f32(float) #2
declare <8 x float> @llvm.fabs.v8f32(<8 x float>) #2
declare float @llvm.sqrt.f32(float) #2
declare float @llvm.exp2.f32(float) #2
declare float @llvm.cos.f32(float) #2
declare float @llvm.sin.f32(float) #2
declare float @llvm.rint.f32(float) #2
declare float @llvm.maxnum.f32(float, float) #2
declare float @llvm.minnum.f32(float, float) #2
declare i32 @llvm.umin.i32(i32, i32) #2

attributes #0 = { nounwind "amdgpu-flat-work-group-size"="128,256" "target-cpu"="gfx1151" "target-features"="+wavefrontsize32,-wavefrontsize64" }
attributes #1 = { nounwind "amdgpu-flat-work-group-size"="32,64"   "target-cpu"="gfx1151" "target-features"="+wavefrontsize32,-wavefrontsize64" }
attributes #2 = { nounwind readnone speculatable willreturn }
attributes #3 = { convergent nounwind }
attributes #4 = { nounwind "amdgpu-flat-work-group-size"="128,128" "amdgpu-waves-per-eu"="8,10" "target-cpu"="gfx1151" "target-features"="+wavefrontsize32,-wavefrontsize64" }
attributes #5 = { nounwind "amdgpu-flat-work-group-size"="128,128" "amdgpu-waves-per-eu"="4,8"  "target-cpu"="gfx1151" "target-features"="+wavefrontsize32,-wavefrontsize64" }
attributes #6 = { nounwind "amdgpu-flat-work-group-size"="128,128" "amdgpu-waves-per-eu"="10,12" "target-cpu"="gfx1151" "target-features"="+wavefrontsize32,-wavefrontsize64" }
attributes #7 = { nounwind "amdgpu-flat-work-group-size"="128,128" "target-cpu"="gfx1151" "target-features"="+wavefrontsize32,-wavefrontsize64" }

