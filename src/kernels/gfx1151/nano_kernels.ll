; jaikooo-nano — Hand-Tuned Bare-Metal Wave32 gfx1151 (RDNA 3.5) Kernels for Mistral 5 Nano (NemoChonk-95B-A7B)
; Zero scratch spills, Wave32 register-only reductions, 128-bit sdot4 Q8_0, 2-block/wave v_perm_b32 MXFP4,
; Zero-LDS 4-VGPR Householder-3 [64x128] Gated Delta Product, Flash MQA + Lightning Indexer.
; Ninmu Labs — MIT License

target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

@lds_red4   = internal addrspace(3) global [4 x float]   undef, align 16
@lds_am_v   = internal addrspace(3) global [8 x float]   undef, align 16
@lds_am_v2  = internal addrspace(3) global [8 x float]   undef, align 16
@lds_am_i   = internal addrspace(3) global [8 x i32]     undef, align 16
@lds_r_prob = internal addrspace(3) global [512 x float] undef, align 16
@lds_r_sel  = internal addrspace(3) global [512 x float] undef, align 16

; ============================================================================
; Wave32 Register-Only Primitives (ZERO LDS!)
; ============================================================================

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

define internal float @softplus_f32(float %x) alwaysinline {
  %hi = fcmp ogt float %x, 20.0
  %xc = select i1 %hi, float 0.0, float %x
  %ex = call float @exp_f32(float %xc)
  %p1 = fadd float 1.0, %ex
  %l2 = call float @llvm.log2.f32(float %p1)
  %ln = fmul float %l2, 0x3FE62E4300000000
  %r  = select i1 %hi, float %x, float %ln
  ret float %r
}

; NemoChonk soft-capped squared ReLU: y = max(0, 16 * tanh(x / 16))^2
define internal float @softcap_relu_sqr(float %x) alwaysinline {
  %pos = fcmp ogt float %x, 0.0
  %xc  = select i1 %pos, float %x, float 0.0
  %nx  = fmul float %xc, -1.250000e-01
  %e   = call float @exp_f32(float %nx)
  %num = fsub float 1.0, %e
  %den = fadd float 1.0, %e
  %th  = fdiv float %num, %den
  %sc  = fmul float %th, 16.0
  %sq  = fmul float %sc, %sc
  %r   = select i1 %pos, float %sq, float 0.0
  ret float %r
}

define internal float @fp4_e2m1_to_f32(i32 %nib) alwaysinline {
  %msel = and i32 %nib, 7
  %hb   = call i32 @llvm.amdgcn.perm(i32 1178878528, i32 1044133888, i32 %msel)
  %hb8  = and i32 %hb, 255
  %sbit = and i32 %nib, 8
  %s8   = shl i32 %sbit, 4
  %hi   = or i32 %hb8, %s8
  %f16i = shl i32 %hi, 8
  %f16t = trunc i32 %f16i to i16
  %h    = bitcast i16 %f16t to half
  %f    = fpext half %h to float
  ret float %f
}

define internal float @e8m0_to_f32(i8 %eb) alwaysinline {
  %e32 = zext i8 %eb to i32
  %z   = icmp eq i32 %e32, 0
  %sh  = shl i32 %e32, 23
  %u   = select i1 %z, i32 4194304, i32 %sh
  %f   = bitcast i32 %u to float
  ret float %f
}

define internal float @q8_sdot4_one(
    <4 x i32> %w, float %df, ptr addrspace(1) %xi_base, ptr addrspace(1) %xs_base,
    i64 %k64, i64 %b64, float %acc) alwaysinline {
  %px = getelementptr inbounds i8, ptr addrspace(1) %xi_base, i64 %k64
  %ps = getelementptr inbounds float, ptr addrspace(1) %xs_base, i64 %b64
  %x  = load <4 x i32>, ptr addrspace(1) %px, align 16
  %xs = load float, ptr addrspace(1) %ps, align 4
  %w0 = extractelement <4 x i32> %w, i32 0
  %w1 = extractelement <4 x i32> %w, i32 1
  %w2 = extractelement <4 x i32> %w, i32 2
  %w3 = extractelement <4 x i32> %w, i32 3
  %x0 = extractelement <4 x i32> %x, i32 0
  %x1 = extractelement <4 x i32> %x, i32 1
  %x2 = extractelement <4 x i32> %x, i32 2
  %x3 = extractelement <4 x i32> %x, i32 3
  %d0 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w0, i1 true, i32 %x0, i32 0,   i1 false)
  %d1 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w1, i1 true, i32 %x1, i32 %d0, i1 false)
  %d2 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w2, i1 true, i32 %x2, i32 %d1, i1 false)
  %d3 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w3, i1 true, i32 %x3, i32 %d2, i1 false)
  %df_i = sitofp i32 %d3 to float
  %sc = fmul float %df, %xs
  %r  = call float @llvm.fma.f32(float %sc, float %df_i, float %acc)
  ret float %r
}

; ============================================================================
; 1. nano_embed_hc_init_w32 — Decode Q8_0 tok_embd -> streams[B, n_streams, D]
;    Grid: (B * (D / 32)) * 32, WG: 32
; ============================================================================
define amdgpu_kernel void @nano_embed_hc_init_w32(
    ptr addrspace(1) noalias readonly %w_q8,
    ptr addrspace(1) noalias readonly %tok_ids,
    ptr addrspace(1) noalias writeonly %out,
    i32 %D,
    i32 %B,
    i32 %n_streams) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %nb   = lshr i32 %D, 5
  %b    = udiv i32 %gid, %nb
  %blk  = urem i32 %gid, %nb
  %ok   = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %exit

work:
  %b64   = zext i32 %b to i64
  %pt    = getelementptr inbounds i32, ptr addrspace(1) %tok_ids, i64 %b64
  %tid   = load i32, ptr addrspace(1) %pt, align 4
  %t64   = zext i32 %tid to i64
  %nb64  = zext i32 %nb to i64
  %blk64 = zext i32 %blk to i64
  %rblks = mul i64 %t64, %nb64
  %gb    = add i64 %rblks, %blk64
  %boff  = mul i64 %gb, 34
  %pb    = getelementptr inbounds i8, ptr addrspace(1) %w_q8, i64 %boff
  %dh    = load half, ptr addrspace(1) %pb, align 2
  %df    = fpext half %dh to float
  %qoff  = add i32 %lane, 2
  %q64   = zext i32 %qoff to i64
  %pq    = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %q64
  %qb    = load i8, ptr addrspace(1) %pq, align 1
  %qf    = sitofp i8 %qb to float
  %val   = fmul float %qf, %df

  %D64   = zext i32 %D to i64
  %ns64  = zext i32 %n_streams to i64
  %k0    = shl i32 %blk, 5
  %k     = add i32 %k0, %lane
  %k64   = zext i32 %k to i64
  %bstr  = mul i64 %b64, %ns64
  %bo    = mul i64 %bstr, %D64
  %idx0  = add i64 %bo, %k64
  %p0    = getelementptr inbounds float, ptr addrspace(1) %out, i64 %idx0
  store float %val, ptr addrspace(1) %p0, align 4
  %is3   = icmp uge i32 %n_streams, 3
  br i1 %is3, label %st3, label %exit

st3:
  %idx1 = add i64 %idx0, %D64
  %p1   = getelementptr inbounds float, ptr addrspace(1) %out, i64 %idx1
  store float %val, ptr addrspace(1) %p1, align 4
  %idx2 = add i64 %idx1, %D64
  %p2   = getelementptr inbounds float, ptr addrspace(1) %out, i64 %idx2
  store float %val, ptr addrspace(1) %p2, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 2. nano_hc_read_rms_w32 — Fused 3-stream HC weighted read + RMSNorm
;    Grid: B * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_hc_read_rms_w32(
    ptr addrspace(1) noalias readonly %streams,
    ptr addrspace(1) noalias readonly %hc_w,
    ptr addrspace(1) noalias readonly %norm_w,
    ptr addrspace(1) noalias %out,
    i32 %D,
    i32 %B,
    float %eps) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %b    = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok   = icmp ult i32 %b, %B
  br i1 %ok, label %prep, label %exit

prep:
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %w0   = load float, ptr addrspace(1) %hc_w, align 4
  %pw1  = getelementptr inbounds float, ptr addrspace(1) %hc_w, i64 1
  %w1   = load float, ptr addrspace(1) %pw1, align 4
  %pw2  = getelementptr inbounds float, ptr addrspace(1) %hc_w, i64 2
  %w2   = load float, ptr addrspace(1) %pw2, align 4

  %D64  = zext i32 %D to i64
  %b64  = zext i32 %b to i64
  %s3   = mul i64 %D64, 3
  %sb   = mul i64 %b64, %s3
  %s0p  = getelementptr inbounds float, ptr addrspace(1) %streams, i64 %sb
  %s1p  = getelementptr inbounds float, ptr addrspace(1) %s0p, i64 %D64
  %s2p  = getelementptr inbounds float, ptr addrspace(1) %s1p, i64 %D64
  %ob   = mul i64 %b64, %D64
  %op   = getelementptr inbounds float, ptr addrspace(1) %out, i64 %ob
  br label %p1

p1:
  %i   = phi i32 [ %tid, %prep ], [ %in, %p1_body ]
  %ss  = phi float [ 0.0, %prep ], [ %ssn, %p1_body ]
  %c1  = icmp ult i32 %i, %D
  br i1 %c1, label %p1_body, label %red

p1_body:
  %i64 = zext i32 %i to i64
  %ps0 = getelementptr inbounds float, ptr addrspace(1) %s0p, i64 %i64
  %ps1 = getelementptr inbounds float, ptr addrspace(1) %s1p, i64 %i64
  %ps2 = getelementptr inbounds float, ptr addrspace(1) %s2p, i64 %i64
  %v0  = load float, ptr addrspace(1) %ps0, align 4
  %v1  = load float, ptr addrspace(1) %ps1, align 4
  %v2  = load float, ptr addrspace(1) %ps2, align 4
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
  %pl  = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_red4, i64 0, i64 %w64
  store float %ws, ptr addrspace(3) %pl, align 4
  br label %sync1

sync1:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %r0  = load float, ptr addrspace(3) @lds_red4, align 4
  %pr1 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_red4, i64 0, i64 1
  %r1  = load float, ptr addrspace(3) %pr1, align 4
  %pr2 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_red4, i64 0, i64 2
  %r2  = load float, ptr addrspace(3) %pr2, align 4
  %pr3 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_red4, i64 0, i64 3
  %r3  = load float, ptr addrspace(3) %pr3, align 4
  %t01 = fadd float %r0, %r1
  %t23 = fadd float %r2, %r3
  %tot = fadd float %t01, %t23
  %Df  = uitofp i32 %D to float
  %ms  = fdiv float %tot, %Df
  %mse = fadd float %ms, %eps
  %sq  = call float @llvm.sqrt.f32(float %mse)
  %inv = fdiv float 1.0, %sq
  br label %p2

p2:
  %j  = phi i32 [ %tid, %sync1 ], [ %jn, %p2_body ]
  %c2 = icmp ult i32 %j, %D
  br i1 %c2, label %p2_body, label %exit

p2_body:
  %j64 = zext i32 %j to i64
  %po2 = getelementptr inbounds float, ptr addrspace(1) %op, i64 %j64
  %xv  = load float, ptr addrspace(1) %po2, align 4
  %pnw = getelementptr inbounds float, ptr addrspace(1) %norm_w, i64 %j64
  %nw  = load float, ptr addrspace(1) %pnw, align 4
  %nv  = fmul float %xv, %inv
  %yv  = fmul float %nv, %nw
  store float %yv, ptr addrspace(1) %po2, align 4
  %jn  = add i32 %j, 128
  br label %p2

exit:
  ret void
}

; ============================================================================
; 3. nano_hc_write_w32 — In-place 3-stream HC mix + scaled update write
;    mix_f32[9] = [s_out * 3 + s_in].
;    Grid: ((B * D + 127) / 128) * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_hc_write_w32(
    ptr addrspace(1) noalias %streams,
    ptr addrspace(1) noalias readonly %mix_f32,
    ptr addrspace(1) noalias readonly %wr_w,
    ptr addrspace(1) noalias readonly %upd,
    i32 %D,
    i32 %B) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %g0  = shl i32 %gid, 7
  %idx = add i32 %g0, %tid
  %tot = mul i32 %B, %D
  %ok  = icmp ult i32 %idx, %tot
  br i1 %ok, label %work, label %exit

work:
  %b   = udiv i32 %idx, %D
  %e   = urem i32 %idx, %D
  %D64 = zext i32 %D to i64
  %b64 = zext i32 %b to i64
  %e64 = zext i32 %e to i64
  %i64 = zext i32 %idx to i64

  %s3  = mul i64 %D64, 3
  %sb  = mul i64 %b64, %s3
  %o0  = add i64 %sb, %e64
  %o1  = add i64 %o0, %D64
  %o2  = add i64 %o1, %D64

  %ps0 = getelementptr inbounds float, ptr addrspace(1) %streams, i64 %o0
  %ps1 = getelementptr inbounds float, ptr addrspace(1) %streams, i64 %o1
  %ps2 = getelementptr inbounds float, ptr addrspace(1) %streams, i64 %o2
  %s0  = load float, ptr addrspace(1) %ps0, align 4
  %s1  = load float, ptr addrspace(1) %ps1, align 4
  %s2  = load float, ptr addrspace(1) %ps2, align 4

  %pu  = getelementptr inbounds float, ptr addrspace(1) %upd, i64 %i64
  %u   = load float, ptr addrspace(1) %pu, align 4

  %m00 = load float, ptr addrspace(1) %mix_f32, align 4
  %pm1 = getelementptr inbounds float, ptr addrspace(1) %mix_f32, i64 1
  %m01 = load float, ptr addrspace(1) %pm1, align 4
  %pm2 = getelementptr inbounds float, ptr addrspace(1) %mix_f32, i64 2
  %m02 = load float, ptr addrspace(1) %pm2, align 4
  %pm3 = getelementptr inbounds float, ptr addrspace(1) %mix_f32, i64 3
  %m10 = load float, ptr addrspace(1) %pm3, align 4
  %pm4 = getelementptr inbounds float, ptr addrspace(1) %mix_f32, i64 4
  %m11 = load float, ptr addrspace(1) %pm4, align 4
  %pm5 = getelementptr inbounds float, ptr addrspace(1) %mix_f32, i64 5
  %m12 = load float, ptr addrspace(1) %pm5, align 4
  %pm6 = getelementptr inbounds float, ptr addrspace(1) %mix_f32, i64 6
  %m20 = load float, ptr addrspace(1) %pm6, align 4
  %pm7 = getelementptr inbounds float, ptr addrspace(1) %mix_f32, i64 7
  %m21 = load float, ptr addrspace(1) %pm7, align 4
  %pm8 = getelementptr inbounds float, ptr addrspace(1) %mix_f32, i64 8
  %m22 = load float, ptr addrspace(1) %pm8, align 4

  %w0  = load float, ptr addrspace(1) %wr_w, align 4
  %pw1 = getelementptr inbounds float, ptr addrspace(1) %wr_w, i64 1
  %w1  = load float, ptr addrspace(1) %pw1, align 4
  %pw2 = getelementptr inbounds float, ptr addrspace(1) %wr_w, i64 2
  %w2  = load float, ptr addrspace(1) %pw2, align 4

  %a00 = fmul float %m00, %s0
  %a01 = call float @llvm.fma.f32(float %m01, float %s1, float %a00)
  %a02 = call float @llvm.fma.f32(float %m02, float %s2, float %a01)
  %n0  = call float @llvm.fma.f32(float %w0,  float %u,  float %a02)

  %a10 = fmul float %m10, %s0
  %a11 = call float @llvm.fma.f32(float %m11, float %s1, float %a10)
  %a12 = call float @llvm.fma.f32(float %m12, float %s2, float %a11)
  %n1  = call float @llvm.fma.f32(float %w1,  float %u,  float %a12)

  %a20 = fmul float %m20, %s0
  %a21 = call float @llvm.fma.f32(float %m21, float %s1, float %a20)
  %a22 = call float @llvm.fma.f32(float %m22, float %s2, float %a21)
  %n2  = call float @llvm.fma.f32(float %w2,  float %u,  float %a22)

  store float %n0, ptr addrspace(1) %ps0, align 4
  store float %n1, ptr addrspace(1) %ps1, align 4
  store float %n2, ptr addrspace(1) %ps2, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 4. nano_rmsnorm_w32 — Standard RMSNorm (D multiple of 32, B >= 1)
;    Grid: B * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_rmsnorm_w32(
    ptr addrspace(1) readonly %x,
    ptr addrspace(1) noalias readonly %w,
    ptr addrspace(1) writeonly %out,
    i32 %D,
    i32 %B,
    float %eps) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %b   = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok  = icmp ult i32 %b, %B
  br i1 %ok, label %prep, label %exit

prep:
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %D64  = zext i32 %D to i64
  %b64  = zext i32 %b to i64
  %bo   = mul i64 %b64, %D64
  %xp   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %bo
  %op   = getelementptr inbounds float, ptr addrspace(1) %out, i64 %bo
  br label %p1

p1:
  %i  = phi i32 [ %tid, %prep ], [ %in, %p1_body ]
  %ss = phi float [ 0.0, %prep ], [ %ssn, %p1_body ]
  %c1 = icmp ult i32 %i, %D
  br i1 %c1, label %p1_body, label %red

p1_body:
  %i64 = zext i32 %i to i64
  %px  = getelementptr inbounds float, ptr addrspace(1) %xp, i64 %i64
  %xv  = load float, ptr addrspace(1) %px, align 4
  %ssn = call float @llvm.fma.f32(float %xv, float %xv, float %ss)
  %in  = add i32 %i, 128
  br label %p1

red:
  %ws = call float @w32_sum(float %ss)
  %l0 = icmp eq i32 %lane, 0
  br i1 %l0, label %stl, label %sy

stl:
  %w64 = zext i32 %wave to i64
  %pl  = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_red4, i64 0, i64 %w64
  store float %ws, ptr addrspace(3) %pl, align 4
  br label %sy

sy:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %r0  = load float, ptr addrspace(3) @lds_red4, align 4
  %pr1 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_red4, i64 0, i64 1
  %r1  = load float, ptr addrspace(3) %pr1, align 4
  %pr2 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_red4, i64 0, i64 2
  %r2  = load float, ptr addrspace(3) %pr2, align 4
  %pr3 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_red4, i64 0, i64 3
  %r3  = load float, ptr addrspace(3) %pr3, align 4
  %t01 = fadd float %r0, %r1
  %t23 = fadd float %r2, %r3
  %tot = fadd float %t01, %t23
  %Df  = uitofp i32 %D to float
  %ms  = fdiv float %tot, %Df
  %mse = fadd float %ms, %eps
  %sq  = call float @llvm.sqrt.f32(float %mse)
  %inv = fdiv float 1.0, %sq
  br label %p2

p2:
  %j  = phi i32 [ %tid, %sy ], [ %jn, %p2_body ]
  %c2 = icmp ult i32 %j, %D
  br i1 %c2, label %p2_body, label %exit

p2_body:
  %j64 = zext i32 %j to i64
  %px2 = getelementptr inbounds float, ptr addrspace(1) %xp, i64 %j64
  %xv2 = load float, ptr addrspace(1) %px2, align 4
  %pw  = getelementptr inbounds float, ptr addrspace(1) %w, i64 %j64
  %wv  = load float, ptr addrspace(1) %pw, align 4
  %nv  = fmul float %xv2, %inv
  %yv  = fmul float %nv, %wv
  %po  = getelementptr inbounds float, ptr addrspace(1) %op, i64 %j64
  store float %yv, ptr addrspace(1) %po, align 4
  %jn  = add i32 %j, 128
  br label %p2

exit:
  ret void
}

; ============================================================================
; 5. nano_layernorm_w32 — Exact 2-pass LayerNorm with weight & bias (Indexer!)
;    Grid: B * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_layernorm_w32(
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias readonly %w,
    ptr addrspace(1) noalias readonly %bias,
    ptr addrspace(1) noalias writeonly %out,
    i32 %D,
    i32 %B,
    float %eps) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %b   = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok  = icmp ult i32 %b, %B
  br i1 %ok, label %prep, label %exit

prep:
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %D64  = zext i32 %D to i64
  %b64  = zext i32 %b to i64
  %bo   = mul i64 %b64, %D64
  %xp   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %bo
  %op   = getelementptr inbounds float, ptr addrspace(1) %out, i64 %bo
  %Df   = uitofp i32 %D to float
  br label %p1

p1:
  %i  = phi i32 [ %tid, %prep ], [ %in, %p1_body ]
  %sm = phi float [ 0.0, %prep ], [ %smn, %p1_body ]
  %c1 = icmp ult i32 %i, %D
  br i1 %c1, label %p1_body, label %r1

p1_body:
  %i64 = zext i32 %i to i64
  %px  = getelementptr inbounds float, ptr addrspace(1) %xp, i64 %i64
  %xv  = load float, ptr addrspace(1) %px, align 4
  %smn = fadd float %sm, %xv
  %in  = add i32 %i, 128
  br label %p1

r1:
  %ws1 = call float @w32_sum(float %sm)
  %l0  = icmp eq i32 %lane, 0
  br i1 %l0, label %st1, label %sy1

st1:
  %w64 = zext i32 %wave to i64
  %pl1 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_red4, i64 0, i64 %w64
  store float %ws1, ptr addrspace(3) %pl1, align 4
  br label %sy1

sy1:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %m0  = load float, ptr addrspace(3) @lds_red4, align 4
  %pm1 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_red4, i64 0, i64 1
  %m1  = load float, ptr addrspace(3) %pm1, align 4
  %pm2 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_red4, i64 0, i64 2
  %m2  = load float, ptr addrspace(3) %pm2, align 4
  %pm3 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_red4, i64 0, i64 3
  %m3  = load float, ptr addrspace(3) %pm3, align 4
  %mt0 = fadd float %m0, %m1
  %mt1 = fadd float %m2, %m3
  %mt  = fadd float %mt0, %mt1
  %mean = fdiv float %mt, %Df
  br label %p2

p2:
  %j  = phi i32 [ %tid, %sy1 ], [ %jn, %p2_body ]
  %vv = phi float [ 0.0, %sy1 ], [ %vvn, %p2_body ]
  %c2 = icmp ult i32 %j, %D
  br i1 %c2, label %p2_body, label %r2

p2_body:
  %j64 = zext i32 %j to i64
  %px2 = getelementptr inbounds float, ptr addrspace(1) %xp, i64 %j64
  %xv2 = load float, ptr addrspace(1) %px2, align 4
  %df  = fsub float %xv2, %mean
  %vvn = call float @llvm.fma.f32(float %df, float %df, float %vv)
  %jn  = add i32 %j, 128
  br label %p2

r2:
  %ws2 = call float @w32_sum(float %vv)
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br i1 %l0, label %st2, label %sy2

st2:
  %w64b = zext i32 %wave to i64
  %pl2  = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_red4, i64 0, i64 %w64b
  store float %ws2, ptr addrspace(3) %pl2, align 4
  br label %sy2

sy2:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %v0  = load float, ptr addrspace(3) @lds_red4, align 4
  %pv1 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_red4, i64 0, i64 1
  %v1  = load float, ptr addrspace(3) %pv1, align 4
  %pv2 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_red4, i64 0, i64 2
  %v2  = load float, ptr addrspace(3) %pv2, align 4
  %pv3 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_red4, i64 0, i64 3
  %v3  = load float, ptr addrspace(3) %pv3, align 4
  %vt0 = fadd float %v0, %v1
  %vt1 = fadd float %v2, %v3
  %vt  = fadd float %vt0, %vt1
  %var = fdiv float %vt, %Df
  %ve  = fadd float %var, %eps
  %sq  = call float @llvm.sqrt.f32(float %ve)
  %inv = fdiv float 1.0, %sq
  br label %p3

p3:
  %k  = phi i32 [ %tid, %sy2 ], [ %kn, %p3_body ]
  %c3 = icmp ult i32 %k, %D
  br i1 %c3, label %p3_body, label %exit

p3_body:
  %k64 = zext i32 %k to i64
  %px3 = getelementptr inbounds float, ptr addrspace(1) %xp, i64 %k64
  %xv3 = load float, ptr addrspace(1) %px3, align 4
  %pw  = getelementptr inbounds float, ptr addrspace(1) %w, i64 %k64
  %wv  = load float, ptr addrspace(1) %pw, align 4
  %pb  = getelementptr inbounds float, ptr addrspace(1) %bias, i64 %k64
  %bv  = load float, ptr addrspace(1) %pb, align 4
  %dm  = fsub float %xv3, %mean
  %nm  = fmul float %dm, %inv
  %yv  = call float @llvm.fma.f32(float %nm, float %wv, float %bv)
  %po  = getelementptr inbounds float, ptr addrspace(1) %op, i64 %k64
  store float %yv, ptr addrspace(1) %po, align 4
  %kn  = add i32 %k, 128
  br label %p3

exit:
  ret void
}

; ============================================================================
; 6. nano_quant_q8_32_w32 — Fast Wave32 F32 -> Q8_0 (int8 + f32 scale)
;    Grid: total_blks * 32, WG: 32
; ============================================================================
define amdgpu_kernel void @nano_quant_q8_32_w32(
    ptr addrspace(1) noalias readonly %x_f32,
    ptr addrspace(1) noalias writeonly %x_i8,
    ptr addrspace(1) noalias writeonly %x_sc,
    i32 %total_blks) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %blk  = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok   = icmp ult i32 %blk, %total_blks
  br i1 %ok, label %work, label %exit

work:
  %blk64 = zext i32 %blk to i64
  %b32   = shl i64 %blk64, 5
  %l64   = zext i32 %lane to i64
  %idx   = add i64 %b32, %l64
  %px    = getelementptr inbounds float, ptr addrspace(1) %x_f32, i64 %idx
  %v     = load float, ptr addrspace(1) %px, align 4
  %av    = call float @llvm.fabs.f32(float %v)
  %amax  = call float @w32_max(float %av)
  %sc    = fmul float %amax, 0x3F80204080000000
  %nz    = fcmp ogt float %amax, 0.0
  %rcp   = call float @llvm.amdgcn.rcp.f32(float %amax)
  %inv0  = fmul float 127.0, %rcp
  %inv   = select i1 %nz, float %inv0, float 0.0
  %vf    = fmul float %v, %inv
  %vr    = call float @llvm.rint.f32(float %vf)
  %vc0   = call float @llvm.maxnum.f32(float %vr, float -127.0)
  %vc1   = call float @llvm.minnum.f32(float %vc0, float 127.0)
  %qi    = fptosi float %vc1 to i32
  %qb0   = and i32 %qi, 255
  %qb1   = call i32 @llvm.amdgcn.ds.swizzle(i32 %qb0, i32 1055)
  %qb1s  = shl i32 %qb1, 8
  %qp01  = or i32 %qb0, %qb1s
  %qp23  = call i32 @llvm.amdgcn.ds.swizzle(i32 %qp01, i32 2079)
  %qp23s = shl i32 %qp23, 16
  %q32   = or i32 %qp01, %qp23s
  %l3    = and i32 %lane, 3
  %is4   = icmp eq i32 %l3, 0
  br i1 %is4, label %wr_q32, label %chk_sc

wr_q32:
  %pq = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %idx
  store i32 %q32, ptr addrspace(1) %pq, align 4
  br label %chk_sc

chk_sc:
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %wr_sc, label %exit

wr_sc:
  %ps = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %blk64
  store float %sc, ptr addrspace(1) %ps, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 7. nano_gemm_q8_sdot4_w32 — 128-bit 2-lane/blk Q8_0 GEMM (arbitrary B >= 1!)
;    Processes 8 tokens per outer pass using v_dot4_i32_iu8 (1 weight load / 8 toks!).
;    Grid: ((M + 3) / 4) * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_gemm_q8_sdot4_w32(
    ptr addrspace(1) noalias readonly %w_q8,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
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
  %nblk    = lshr i32 %K, 5
  %nblk64  = zext i32 %nblk to i64
  %row_b   = mul i64 %nblk64, 34
  %row64   = zext i32 %row to i64
  %row_off = mul i64 %row64, %row_b
  %w_row   = getelementptr inbounds i8, ptr addrspace(1) %w_q8, i64 %row_off
  %sub_blk = lshr i32 %lane, 1
  %sub_ln  = and i32 %lane, 1
  %q_off16 = shl i32 %sub_ln, 4
  %q_off   = add i32 %q_off16, 2
  %q_off64 = zext i32 %q_off to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %is_l0   = icmp eq i32 %lane, 0
  %do_add  = icmp ne i32 %add_flag, 0
  br label %b_outer

b_outer:
  %boff = phi i32 [ 0, %setup ], [ %boff_n, %b_next ]
  %brem = sub i32 %B, %boff
  %bok  = icmp ult i32 %boff, %B
  br i1 %bok, label %b_prep, label %exit

b_prep:
  %bc = icmp ult i32 %brem, 8
  %bn = select i1 %bc, i32 %brem, i32 8
  %bo64 = zext i32 %boff to i64
  %xi_b = mul i64 %bo64, %K64
  %xs_b = mul i64 %bo64, %nblk64
  %y_b  = mul i64 %bo64, %M64
  %xi0  = getelementptr inbounds i8,    ptr addrspace(1) %x_i8, i64 %xi_b
  %xs0  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs_b
  %y0   = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %y_b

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
  %oi2 = mul i64 %b2, %K64
  %xi2 = getelementptr inbounds i8,    ptr addrspace(1) %xi0, i64 %oi2
  %os2 = mul i64 %b2, %nblk64
  %xs2 = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %os2
  %oi3 = mul i64 %b3, %K64
  %xi3 = getelementptr inbounds i8,    ptr addrspace(1) %xi0, i64 %oi3
  %os3 = mul i64 %b3, %nblk64
  %xs3 = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %os3
  %oi4 = mul i64 %b4, %K64
  %xi4 = getelementptr inbounds i8,    ptr addrspace(1) %xi0, i64 %oi4
  %os4 = mul i64 %b4, %nblk64
  %xs4 = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %os4
  %oi5 = mul i64 %b5, %K64
  %xi5 = getelementptr inbounds i8,    ptr addrspace(1) %xi0, i64 %oi5
  %os5 = mul i64 %b5, %nblk64
  %xs5 = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %os5
  %oi6 = mul i64 %b6, %K64
  %xi6 = getelementptr inbounds i8,    ptr addrspace(1) %xi0, i64 %oi6
  %os6 = mul i64 %b6, %nblk64
  %xs6 = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %os6
  %oi7 = mul i64 %b7, %K64
  %xi7 = getelementptr inbounds i8,    ptr addrspace(1) %xi0, i64 %oi7
  %os7 = mul i64 %b7, %nblk64
  %xs7 = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %os7

  %is_b1 = icmp eq i32 %bn, 1
  br i1 %is_b1, label %l1_cond, label %l8_cond

l1_cond:
  %b1k = phi i32 [ %sub_blk, %b_prep ], [ %b1k_n, %l1_body ]
  %s0  = phi float [ 0.0, %b_prep ], [ %s0_n, %l1_body ]
  %cm1 = icmp ult i32 %b1k, %nblk
  br i1 %cm1, label %l1_body, label %l1_red

l1_body:
  %b1k64 = zext i32 %b1k to i64
  %bo1   = mul i64 %b1k64, 34
  %pb1   = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %bo1
  %dh1   = load half, ptr addrspace(1) %pb1, align 2
  %df1   = fpext half %dh1 to float
  %pq1   = getelementptr inbounds i8, ptr addrspace(1) %pb1, i64 %q_off64
  %w16_1 = load <4 x i32>, ptr addrspace(1) %pq1, align 2
  %kb1   = shl i32 %b1k, 5
  %ki1   = add i32 %kb1, %q_off16
  %k64_1 = zext i32 %ki1 to i64
  %s0_n  = call float @q8_sdot4_one(<4 x i32> %w16_1, float %df1, ptr addrspace(1) %xi0, ptr addrspace(1) %xs0, i64 %k64_1, i64 %b1k64, float %s0)
  %b1k_n = add i32 %b1k, 16
  br label %l1_cond

l1_red:
  %ts0 = call float @w32_sum(float %s0)
  br i1 %is_l0, label %l1_st, label %b_next

l1_st:
  %py_s0 = getelementptr inbounds float, ptr addrspace(1) %y0, i64 %row64
  br i1 %do_add, label %l1_add, label %l1_wr

l1_add:
  %ov_s0 = load float, ptr addrspace(1) %py_s0, align 4
  %nv_s0 = fadd float %ov_s0, %ts0
  store float %nv_s0, ptr addrspace(1) %py_s0, align 4
  br label %b_next

l1_wr:
  store float %ts0, ptr addrspace(1) %py_s0, align 4
  br label %b_next

l8_cond:
  %b8k = phi i32 [ %sub_blk, %b_prep ], [ %b8k_n, %l8_body ]
  %a0  = phi float [ 0.0, %b_prep ], [ %a0_n, %l8_body ]
  %a1  = phi float [ 0.0, %b_prep ], [ %a1_n, %l8_body ]
  %a2  = phi float [ 0.0, %b_prep ], [ %a2_n, %l8_body ]
  %a3  = phi float [ 0.0, %b_prep ], [ %a3_n, %l8_body ]
  %a4  = phi float [ 0.0, %b_prep ], [ %a4_n, %l8_body ]
  %a5  = phi float [ 0.0, %b_prep ], [ %a5_n, %l8_body ]
  %a6  = phi float [ 0.0, %b_prep ], [ %a6_n, %l8_body ]
  %a7  = phi float [ 0.0, %b_prep ], [ %a7_n, %l8_body ]
  %cm8 = icmp ult i32 %b8k, %nblk
  br i1 %cm8, label %l8_body, label %l8_red

l8_body:
  %b8k64 = zext i32 %b8k to i64
  %bo8   = mul i64 %b8k64, 34
  %pb8   = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %bo8
  %dh8   = load half, ptr addrspace(1) %pb8, align 2
  %df8   = fpext half %dh8 to float
  %pq8   = getelementptr inbounds i8, ptr addrspace(1) %pb8, i64 %q_off64
  %w16_8 = load <4 x i32>, ptr addrspace(1) %pq8, align 2
  %kb8   = shl i32 %b8k, 5
  %ki8   = add i32 %kb8, %q_off16
  %k64_8 = zext i32 %ki8 to i64
  %a0_n  = call float @q8_sdot4_one(<4 x i32> %w16_8, float %df8, ptr addrspace(1) %xi0, ptr addrspace(1) %xs0, i64 %k64_8, i64 %b8k64, float %a0)
  %a1_n  = call float @q8_sdot4_one(<4 x i32> %w16_8, float %df8, ptr addrspace(1) %xi1, ptr addrspace(1) %xs1, i64 %k64_8, i64 %b8k64, float %a1)
  %a2_n  = call float @q8_sdot4_one(<4 x i32> %w16_8, float %df8, ptr addrspace(1) %xi2, ptr addrspace(1) %xs2, i64 %k64_8, i64 %b8k64, float %a2)
  %a3_n  = call float @q8_sdot4_one(<4 x i32> %w16_8, float %df8, ptr addrspace(1) %xi3, ptr addrspace(1) %xs3, i64 %k64_8, i64 %b8k64, float %a3)
  %a4_n  = call float @q8_sdot4_one(<4 x i32> %w16_8, float %df8, ptr addrspace(1) %xi4, ptr addrspace(1) %xs4, i64 %k64_8, i64 %b8k64, float %a4)
  %a5_n  = call float @q8_sdot4_one(<4 x i32> %w16_8, float %df8, ptr addrspace(1) %xi5, ptr addrspace(1) %xs5, i64 %k64_8, i64 %b8k64, float %a5)
  %a6_n  = call float @q8_sdot4_one(<4 x i32> %w16_8, float %df8, ptr addrspace(1) %xi6, ptr addrspace(1) %xs6, i64 %k64_8, i64 %b8k64, float %a6)
  %a7_n  = call float @q8_sdot4_one(<4 x i32> %w16_8, float %df8, ptr addrspace(1) %xi7, ptr addrspace(1) %xs7, i64 %k64_8, i64 %b8k64, float %a7)
  %b8k_n = add i32 %b8k, 16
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
  br i1 %is_l0, label %wloop_init, label %b_next

wloop_init:
  br label %wloop

wloop:
  %wi = phi i32 [ 0, %wloop_init ], [ %wi_n, %wloop_body ]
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
; 8. nano_gemm_f32_w32 — Vectorized v4f32 GEMM (for F32 router, arbitrary B)
;    Grid: ((M + 3) / 4) * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_gemm_f32_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias writeonly %y,
    i32 %M,
    i32 %K,
    i32 %B,
    float %scale) #0 {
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
  %K64   = zext i32 %K to i64
  %M64   = zext i32 %M to i64
  %row64 = zext i32 %row to i64
  %woff  = mul i64 %row64, %K64
  %wrow  = getelementptr inbounds float, ptr addrspace(1) %W, i64 %woff
  %l4    = shl i32 %lane, 2
  %is0   = icmp eq i32 %lane, 0
  br label %bloop

bloop:
  %b  = phi i32 [ 0, %prep ], [ %bn, %bnext ]
  %bc = icmp ult i32 %b, %B
  br i1 %bc, label %bbody, label %exit

bbody:
  %b64 = zext i32 %b to i64
  %xbo = mul i64 %b64, %K64
  %xb  = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xbo
  br label %kloop

kloop:
  %k   = phi i32 [ %l4, %bbody ], [ %kn, %kbody ]
  %acc = phi float [ 0.0, %bbody ], [ %acc3, %kbody ]
  %kc  = icmp ult i32 %k, %K
  br i1 %kc, label %kbody, label %kred

kbody:
  %k64 = zext i32 %k to i64
  %pw  = getelementptr inbounds float, ptr addrspace(1) %wrow, i64 %k64
  %px  = getelementptr inbounds float, ptr addrspace(1) %xb, i64 %k64
  %wv  = load <4 x float>, ptr addrspace(1) %pw, align 16
  %xv  = load <4 x float>, ptr addrspace(1) %px, align 16
  %w0  = extractelement <4 x float> %wv, i32 0
  %w1  = extractelement <4 x float> %wv, i32 1
  %w2  = extractelement <4 x float> %wv, i32 2
  %w3  = extractelement <4 x float> %wv, i32 3
  %x0  = extractelement <4 x float> %xv, i32 0
  %x1  = extractelement <4 x float> %xv, i32 1
  %x2  = extractelement <4 x float> %xv, i32 2
  %x3  = extractelement <4 x float> %xv, i32 3
  %acc0 = call float @llvm.fma.f32(float %w0, float %x0, float %acc)
  %acc1 = call float @llvm.fma.f32(float %w1, float %x1, float %acc0)
  %acc2 = call float @llvm.fma.f32(float %w2, float %x2, float %acc1)
  %acc3 = call float @llvm.fma.f32(float %w3, float %x3, float %acc2)
  %kn   = add i32 %k, 128
  br label %kloop

kred:
  %tot = call float @w32_sum(float %acc)
  br i1 %is0, label %st, label %bnext

st:
  %sc  = fmul float %tot, %scale
  %ybo = mul i64 %b64, %M64
  %yi  = add i64 %ybo, %row64
  %py  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi
  store float %sc, ptr addrspace(1) %py, align 4
  br label %bnext

bnext:
  %bn = add i32 %b, 1
  br label %bloop

exit:
  ret void
}

; ============================================================================
; 9. nano_gemm_f16_w32 — Vectorized F16 GEMM (F16 routers + scaled indexer_proj)
;    Grid: ((M + 3) / 4) * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_gemm_f16_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias writeonly %y,
    i32 %M,
    i32 %K,
    i32 %B,
    float %scale) #0 {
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
  %K64   = zext i32 %K to i64
  %M64   = zext i32 %M to i64
  %row64 = zext i32 %row to i64
  %woff  = mul i64 %row64, %K64
  %wrow  = getelementptr inbounds half, ptr addrspace(1) %W, i64 %woff
  %l4    = shl i32 %lane, 2
  %is0   = icmp eq i32 %lane, 0
  br label %bloop

bloop:
  %b  = phi i32 [ 0, %prep ], [ %bn, %bnext ]
  %bc = icmp ult i32 %b, %B
  br i1 %bc, label %bbody, label %exit

bbody:
  %b64 = zext i32 %b to i64
  %xbo = mul i64 %b64, %K64
  %xb  = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xbo
  br label %kloop

kloop:
  %k   = phi i32 [ %l4, %bbody ], [ %kn, %kbody ]
  %acc = phi float [ 0.0, %bbody ], [ %acc3, %kbody ]
  %kc  = icmp ult i32 %k, %K
  br i1 %kc, label %kbody, label %kred

kbody:
  %k64 = zext i32 %k to i64
  %pw  = getelementptr inbounds half,  ptr addrspace(1) %wrow, i64 %k64
  %px  = getelementptr inbounds float, ptr addrspace(1) %xb,   i64 %k64
  %wh  = load <4 x half>,  ptr addrspace(1) %pw, align 8
  %wv  = fpext <4 x half> %wh to <4 x float>
  %xv  = load <4 x float>, ptr addrspace(1) %px, align 16
  %w0  = extractelement <4 x float> %wv, i32 0
  %w1  = extractelement <4 x float> %wv, i32 1
  %w2  = extractelement <4 x float> %wv, i32 2
  %w3  = extractelement <4 x float> %wv, i32 3
  %x0  = extractelement <4 x float> %xv, i32 0
  %x1  = extractelement <4 x float> %xv, i32 1
  %x2  = extractelement <4 x float> %xv, i32 2
  %x3  = extractelement <4 x float> %xv, i32 3
  %acc0 = call float @llvm.fma.f32(float %w0, float %x0, float %acc)
  %acc1 = call float @llvm.fma.f32(float %w1, float %x1, float %acc0)
  %acc2 = call float @llvm.fma.f32(float %w2, float %x2, float %acc1)
  %acc3 = call float @llvm.fma.f32(float %w3, float %x3, float %acc2)
  %kn   = add i32 %k, 128
  br label %kloop

kred:
  %tot = call float @w32_sum(float %acc)
  br i1 %is0, label %st, label %bnext

st:
  %sc  = fmul float %tot, %scale
  %ybo = mul i64 %b64, %M64
  %yi  = add i64 %ybo, %row64
  %py  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi
  store float %sc, ptr addrspace(1) %py, align 4
  br label %bnext

bnext:
  %bn = add i32 %b, 1
  br label %bloop

exit:
  ret void
}

; ============================================================================
; 10. nano_gdp_conv_silu_w32 — Causal k=4 depthwise Conv1D + SiLU + state save
;     Reads directly from separate q[B,3072], k[B,9216], v[B,4608] (0 concat copy!).
;     conv_w: [16896, 4] f32; conv_st: [3, 16896] f32; mixed_out: [B, 16896] f32.
;     Grid: ((16896 + 127) / 128) * 128 = 132 * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_gdp_conv_silu_w32(
    ptr addrspace(1) noalias readonly %q_in,
    ptr addrspace(1) noalias readonly %k_in,
    ptr addrspace(1) noalias readonly %v_in,
    ptr addrspace(1) noalias readonly %conv_w,
    ptr addrspace(1) noalias %conv_st,
    ptr addrspace(1) noalias writeonly %mixed_out,
    ptr addrspace(1) noalias writeonly %snap_conv,
    i32 %B,
    i32 %save_state,
    i32 %n_heads) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %g0    = shl i32 %gid, 7
  %c     = add i32 %g0, %tid
  %nch   = mul i32 %n_heads, 704
  %ok    = icmp ult i32 %c, %nch
  br i1 %ok, label %prep, label %exit

prep:
  %c64   = zext i32 %c to i64
  %nh64  = zext i32 %n_heads to i64
  %nch64 = zext i32 %nch to i64
  %nch2  = shl i64 %nch64, 1
  %nch3  = mul i64 %nch64, 3
  %qkvg_s = mul i64 %nh64, 768
  %q_lim = shl i32 %n_heads, 7
  %k_lim = mul i32 %n_heads, 512
  %q_s64 = zext i32 %q_lim to i64
  %k_s64 = mul i64 %nh64, 384
  %v_s64 = mul i64 %nh64, 192

  %cw0i = shl i64 %c64, 2
  %pcw  = getelementptr inbounds float, ptr addrspace(1) %conv_w, i64 %cw0i
  %wv   = load <4 x float>, ptr addrspace(1) %pcw, align 16
  %w0   = extractelement <4 x float> %wv, i32 0
  %w1   = extractelement <4 x float> %wv, i32 1
  %w2   = extractelement <4 x float> %wv, i32 2
  %w3   = extractelement <4 x float> %wv, i32 3

  %ps0  = getelementptr inbounds float, ptr addrspace(1) %conv_st, i64 %c64
  %i1   = add i64 %c64, %nch64
  %ps1  = getelementptr inbounds float, ptr addrspace(1) %conv_st, i64 %i1
  %i2   = add i64 %c64, %nch2
  %ps2  = getelementptr inbounds float, ptr addrspace(1) %conv_st, i64 %i2
  %is0  = load float, ptr addrspace(1) %ps0, align 4
  %is1  = load float, ptr addrspace(1) %ps1, align 4
  %is2  = load float, ptr addrspace(1) %ps2, align 4

  %is_pk = icmp eq ptr addrspace(1) %k_in, null
  %is_q  = icmp ult i32 %c, %q_lim
  %is_k  = icmp ult i32 %c, %k_lim
  %ck    = sub i32 %c, %q_lim
  %cv    = sub i32 %c, %k_lim
  %ck64  = zext i32 %ck to i64
  %cv64  = zext i32 %cv to i64
  br label %tloop

tloop:
  %t  = phi i32   [ 0, %prep ],    [ %tn, %tstep_end ]
  %s0 = phi float [ %is0, %prep ], [ %s1, %tstep_end ]
  %s1 = phi float [ %is1, %prep ], [ %s2, %tstep_end ]
  %s2 = phi float [ %is2, %prep ], [ %xt, %tstep_end ]
  %tc = icmp ult i32 %t, %B
  br i1 %tc, label %tbody, label %done

tbody:
  %t64 = zext i32 %t to i64
  br i1 %is_pk, label %rd_pk, label %chk_q

rd_pk:
  %pko = mul i64 %t64, %qkvg_s
  %pki = add i64 %pko, %c64
  %ppk = getelementptr inbounds float, ptr addrspace(1) %q_in, i64 %pki
  %xpk = load float, ptr addrspace(1) %ppk, align 4
  br label %tstep

chk_q:
  br i1 %is_q, label %rd_q, label %chk_k

rd_q:
  %qo  = mul i64 %t64, %q_s64
  %qi  = add i64 %qo, %c64
  %pq  = getelementptr inbounds float, ptr addrspace(1) %q_in, i64 %qi
  %xq  = load float, ptr addrspace(1) %pq, align 4
  br label %tstep

chk_k:
  br i1 %is_k, label %rd_k, label %rd_v

rd_k:
  %ko  = mul i64 %t64, %k_s64
  %ki  = add i64 %ko, %ck64
  %pk  = getelementptr inbounds float, ptr addrspace(1) %k_in, i64 %ki
  %xk  = load float, ptr addrspace(1) %pk, align 4
  br label %tstep

rd_v:
  %vo  = mul i64 %t64, %v_s64
  %vi  = add i64 %vo, %cv64
  %pv  = getelementptr inbounds float, ptr addrspace(1) %v_in, i64 %vi
  %xv  = load float, ptr addrspace(1) %pv, align 4
  br label %tstep

tstep:
  %xt  = phi float [ %xpk, %rd_pk ], [ %xq, %rd_q ], [ %xk, %rd_k ], [ %xv, %rd_v ]
  %p0  = fmul float %s0, %w0
  %p1  = call float @llvm.fma.f32(float %s1, float %w1, float %p0)
  %p2  = call float @llvm.fma.f32(float %s2, float %w2, float %p1)
  %sum = call float @llvm.fma.f32(float %xt, float %w3, float %p2)
  %act = call float @silu_f32(float %sum)
  %mo  = mul i64 %t64, %nch64
  %mi  = add i64 %mo, %c64
  %pm  = getelementptr inbounds float, ptr addrspace(1) %mixed_out, i64 %mi
  store float %act, ptr addrspace(1) %pm, align 4
  %has_sn = icmp ne ptr addrspace(1) %snap_conv, null
  br i1 %has_sn, label %wr_sn, label %tstep_end

wr_sn:
  %sno0 = mul i64 %t64, %nch3
  %sn0  = add i64 %sno0, %c64
  %sn1  = add i64 %sn0, %nch64
  %sn2  = add i64 %sn1, %nch64
  %psn0 = getelementptr inbounds float, ptr addrspace(1) %snap_conv, i64 %sn0
  %psn1 = getelementptr inbounds float, ptr addrspace(1) %snap_conv, i64 %sn1
  %psn2 = getelementptr inbounds float, ptr addrspace(1) %snap_conv, i64 %sn2
  store float %s1, ptr addrspace(1) %psn0, align 4
  store float %s2, ptr addrspace(1) %psn1, align 4
  store float %xt, ptr addrspace(1) %psn2, align 4
  br label %tstep_end

tstep_end:
  %tn  = add i32 %t, 1
  br label %tloop

done:
  %sv = icmp ne i32 %save_state, 0
  br i1 %sv, label %st_sv, label %exit

st_sv:
  store float %s0, ptr addrspace(1) %ps0, align 4
  store float %s1, ptr addrspace(1) %ps1, align 4
  store float %s2, ptr addrspace(1) %ps2, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 11. nano_gdp_recur_w32 — Zero-LDS 4-VGPR Householder-3 [64x128] GDP Kernel!
;     24 heads x 64 rows = 1536 Wave32s -> 384 WGs x 128 threads (4 rows/WG).
;     Fuses softplus + exp + sigmoid + L2-norm(q,k,1e-6) + 3 Householder updates + read!
;     Grid: 384 * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_gdp_recur_w32(
    ptr addrspace(1) noalias readonly %mixed,
    ptr addrspace(1) noalias readonly %alpha,
    ptr addrspace(1) noalias readonly %beta_raw,
    ptr addrspace(1) noalias readonly %ssm_a,
    ptr addrspace(1) noalias readonly %ssm_dt_b,
    ptr addrspace(1) noalias %state,
    ptr addrspace(1) noalias writeonly %out,
    ptr addrspace(1) noalias writeonly %snap_state,
    i32 %B,
    i32 %save_state,
    i32 %n_heads) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %head  = lshr i32 %gid, 4
  %rg    = and i32 %gid, 15
  %rg4   = shl i32 %rg, 2
  %row_j = add i32 %rg4, %wave
  %l4    = shl i32 %lane, 2

  %nh64   = zext i32 %n_heads to i64
  %ab_str = shl i64 %nh64, 2
  %m_str  = mul i64 %nh64, 704
  %k0_c   = shl i64 %nh64, 7
  %k1_c   = shl i64 %nh64, 8
  %k2_c   = mul i64 %nh64, 384
  %v0_c   = shl i64 %nh64, 9
  %v1_c   = mul i64 %nh64, 576
  %v2_c   = mul i64 %nh64, 640
  %b2_c   = shl i64 %nh64, 1
  %y_str  = shl i64 %nh64, 6
  %gs_str = shl i64 %nh64, 13

  %h64   = zext i32 %head to i64
  %rj64  = zext i32 %row_j to i64
  %l4_64 = zext i32 %l4 to i64

  ; State offset: ((head * 64 + row_j) * 128) + lane*4
  %hrow  = shl i64 %h64, 6
  %gr    = add i64 %hrow, %rj64
  %soff0 = shl i64 %gr, 7
  %soff  = add i64 %soff0, %l4_64
  %pst   = getelementptr inbounds float, ptr addrspace(1) %state, i64 %soff
  %sv0   = load <4 x float>, ptr addrspace(1) %pst, align 16
  %is0   = extractelement <4 x float> %sv0, i32 0
  %is1   = extractelement <4 x float> %sv0, i32 1
  %is2   = extractelement <4 x float> %sv0, i32 2
  %is3   = extractelement <4 x float> %sv0, i32 3

  %pa_h  = getelementptr inbounds float, ptr addrspace(1) %ssm_a, i64 %h64
  %a_h   = load float, ptr addrspace(1) %pa_h, align 4
  %pdtb  = getelementptr inbounds float, ptr addrspace(1) %ssm_dt_b, i64 %h64
  %dt_b  = load float, ptr addrspace(1) %pdtb, align 4

  %h128  = shl i64 %h64, 7
  %qh_o  = add i64 %h128, %l4_64
  %is_l0 = icmp eq i32 %lane, 0
  br label %tloop

tloop:
  %t  = phi i32   [ 0, %entry ],   [ %tn, %tbody_next ]
  %s0 = phi float [ %is0, %entry ], [ %u2_s0, %tbody_next ]
  %s1 = phi float [ %is1, %entry ], [ %u2_s1, %tbody_next ]
  %s2 = phi float [ %is2, %entry ], [ %u2_s2, %tbody_next ]
  %s3 = phi float [ %is3, %entry ], [ %u2_s3, %tbody_next ]
  %tc = icmp ult i32 %t, %B
  br i1 %tc, label %tbody, label %done

tbody:
  %t64  = zext i32 %t to i64
  %t96  = mul i64 %t64, %ab_str
  %ai   = add i64 %t96, %h64
  %pal  = getelementptr inbounds float, ptr addrspace(1) %alpha, i64 %ai
  %alv  = load float, ptr addrspace(1) %pal, align 4
  %adt  = fadd float %alv, %dt_b
  %sp   = call float @softplus_f32(float %adt)
  %gv   = fmul float %sp, %a_h
  %dec  = call float @exp_f32(float %gv)
  %d0   = fmul float %s0, %dec
  %d1   = fmul float %s1, %dec
  %d2   = fmul float %s2, %dec
  %d3   = fmul float %s3, %dec

  %mbase = mul i64 %t64, %m_str
  %t72   = add i64 %t96, 0

  ; --- Householder step u = 0 ---
  %k0_o0 = add i64 %mbase, %k0_c
  %k0_o1 = add i64 %k0_o0, %qh_o
  %pk0   = getelementptr inbounds float, ptr addrspace(1) %mixed, i64 %k0_o1
  %k0v   = load <4 x float>, ptr addrspace(1) %pk0, align 16
  %k00   = extractelement <4 x float> %k0v, i32 0
  %k01   = extractelement <4 x float> %k0v, i32 1
  %k02   = extractelement <4 x float> %k0v, i32 2
  %k03   = extractelement <4 x float> %k0v, i32 3
  %kn0a  = fmul float %k00, %k00
  %kn0b  = call float @llvm.fma.f32(float %k01, float %k01, float %kn0a)
  %kn0c  = call float @llvm.fma.f32(float %k02, float %k02, float %kn0b)
  %kn0d  = call float @llvm.fma.f32(float %k03, float %k03, float %kn0c)
  %kn0s  = call float @w32_sum(float %kn0d)
  %kn0e  = fadd float %kn0s, 1.000000e-06
  %kn0q  = call float @llvm.sqrt.f32(float %kn0e)
  %kn0i  = fdiv float 1.0, %kn0q
  %nk00  = fmul float %k00, %kn0i
  %nk01  = fmul float %k01, %kn0i
  %nk02  = fmul float %k02, %kn0i
  %nk03  = fmul float %k03, %kn0i
  %pr0a  = fmul float %d0, %nk00
  %pr0b  = call float @llvm.fma.f32(float %d1, float %nk01, float %pr0a)
  %pr0c  = call float @llvm.fma.f32(float %d2, float %nk02, float %pr0b)
  %pr0d  = call float @llvm.fma.f32(float %d3, float %nk03, float %pr0c)
  %pred0 = call float @w32_sum(float %pr0d)
  %v0_o0 = add i64 %mbase, %v0_c
  %v0_o1 = add i64 %v0_o0, %gr
  %pv0   = getelementptr inbounds float, ptr addrspace(1) %mixed, i64 %v0_o1
  %vv0   = load float, ptr addrspace(1) %pv0, align 4
  %bi0   = add i64 %t72, %h64
  %pbt0  = getelementptr inbounds float, ptr addrspace(1) %beta_raw, i64 %bi0
  %btr0  = load float, ptr addrspace(1) %pbt0, align 4
  %bt0   = call float @sig_f32(float %btr0)
  %df0   = fsub float %vv0, %pred0
  %dl0   = fmul float %df0, %bt0
  %u0_s0 = call float @llvm.fma.f32(float %dl0, float %nk00, float %d0)
  %u0_s1 = call float @llvm.fma.f32(float %dl0, float %nk01, float %d1)
  %u0_s2 = call float @llvm.fma.f32(float %dl0, float %nk02, float %d2)
  %u0_s3 = call float @llvm.fma.f32(float %dl0, float %nk03, float %d3)

  ; --- Householder step u = 1 ---
  %k1_o0 = add i64 %mbase, %k1_c
  %k1_o1 = add i64 %k1_o0, %qh_o
  %pk1   = getelementptr inbounds float, ptr addrspace(1) %mixed, i64 %k1_o1
  %k1v   = load <4 x float>, ptr addrspace(1) %pk1, align 16
  %k10   = extractelement <4 x float> %k1v, i32 0
  %k11   = extractelement <4 x float> %k1v, i32 1
  %k12   = extractelement <4 x float> %k1v, i32 2
  %k13   = extractelement <4 x float> %k1v, i32 3
  %kn1a  = fmul float %k10, %k10
  %kn1b  = call float @llvm.fma.f32(float %k11, float %k11, float %kn1a)
  %kn1c  = call float @llvm.fma.f32(float %k12, float %k12, float %kn1b)
  %kn1d  = call float @llvm.fma.f32(float %k13, float %k13, float %kn1c)
  %kn1s  = call float @w32_sum(float %kn1d)
  %kn1e  = fadd float %kn1s, 1.000000e-06
  %kn1q  = call float @llvm.sqrt.f32(float %kn1e)
  %kn1i  = fdiv float 1.0, %kn1q
  %nk10  = fmul float %k10, %kn1i
  %nk11  = fmul float %k11, %kn1i
  %nk12  = fmul float %k12, %kn1i
  %nk13  = fmul float %k13, %kn1i
  %pr1a  = fmul float %u0_s0, %nk10
  %pr1b  = call float @llvm.fma.f32(float %u0_s1, float %nk11, float %pr1a)
  %pr1c  = call float @llvm.fma.f32(float %u0_s2, float %nk12, float %pr1b)
  %pr1d  = call float @llvm.fma.f32(float %u0_s3, float %nk13, float %pr1c)
  %pred1 = call float @w32_sum(float %pr1d)
  %v1_o0 = add i64 %mbase, %v1_c
  %v1_o1 = add i64 %v1_o0, %gr
  %pv1   = getelementptr inbounds float, ptr addrspace(1) %mixed, i64 %v1_o1
  %vv1   = load float, ptr addrspace(1) %pv1, align 4
  %bi1a  = add i64 %t72, %nh64
  %bi1   = add i64 %bi1a, %h64
  %pbt1  = getelementptr inbounds float, ptr addrspace(1) %beta_raw, i64 %bi1
  %btr1  = load float, ptr addrspace(1) %pbt1, align 4
  %bt1   = call float @sig_f32(float %btr1)
  %df1   = fsub float %vv1, %pred1
  %dl1   = fmul float %df1, %bt1
  %u1_s0 = call float @llvm.fma.f32(float %dl1, float %nk10, float %u0_s0)
  %u1_s1 = call float @llvm.fma.f32(float %dl1, float %nk11, float %u0_s1)
  %u1_s2 = call float @llvm.fma.f32(float %dl1, float %nk12, float %u0_s2)
  %u1_s3 = call float @llvm.fma.f32(float %dl1, float %nk13, float %u0_s3)

  ; --- Householder step u = 2 ---
  %k2_o0 = add i64 %mbase, %k2_c
  %k2_o1 = add i64 %k2_o0, %qh_o
  %pk2   = getelementptr inbounds float, ptr addrspace(1) %mixed, i64 %k2_o1
  %k2v   = load <4 x float>, ptr addrspace(1) %pk2, align 16
  %k20   = extractelement <4 x float> %k2v, i32 0
  %k21   = extractelement <4 x float> %k2v, i32 1
  %k22   = extractelement <4 x float> %k2v, i32 2
  %k23   = extractelement <4 x float> %k2v, i32 3
  %kn2a  = fmul float %k20, %k20
  %kn2b  = call float @llvm.fma.f32(float %k21, float %k21, float %kn2a)
  %kn2c  = call float @llvm.fma.f32(float %k22, float %k22, float %kn2b)
  %kn2d  = call float @llvm.fma.f32(float %k23, float %k23, float %kn2c)
  %kn2s  = call float @w32_sum(float %kn2d)
  %kn2e  = fadd float %kn2s, 1.000000e-06
  %kn2q  = call float @llvm.sqrt.f32(float %kn2e)
  %kn2i  = fdiv float 1.0, %kn2q
  %nk20  = fmul float %k20, %kn2i
  %nk21  = fmul float %k21, %kn2i
  %nk22  = fmul float %k22, %kn2i
  %nk23  = fmul float %k23, %kn2i
  %pr2a  = fmul float %u1_s0, %nk20
  %pr2b  = call float @llvm.fma.f32(float %u1_s1, float %nk21, float %pr2a)
  %pr2c  = call float @llvm.fma.f32(float %u1_s2, float %nk22, float %pr2b)
  %pr2d  = call float @llvm.fma.f32(float %u1_s3, float %nk23, float %pr2c)
  %pred2 = call float @w32_sum(float %pr2d)
  %v2_o0 = add i64 %mbase, %v2_c
  %v2_o1 = add i64 %v2_o0, %gr
  %pv2   = getelementptr inbounds float, ptr addrspace(1) %mixed, i64 %v2_o1
  %vv2   = load float, ptr addrspace(1) %pv2, align 4
  %bi2a  = add i64 %t72, %b2_c
  %bi2   = add i64 %bi2a, %h64
  %pbt2  = getelementptr inbounds float, ptr addrspace(1) %beta_raw, i64 %bi2
  %btr2  = load float, ptr addrspace(1) %pbt2, align 4
  %bt2   = call float @sig_f32(float %btr2)
  %df2   = fsub float %vv2, %pred2
  %dl2   = fmul float %df2, %bt2
  %u2_s0 = call float @llvm.fma.f32(float %dl2, float %nk20, float %u1_s0)
  %u2_s1 = call float @llvm.fma.f32(float %dl2, float %nk21, float %u1_s1)
  %u2_s2 = call float @llvm.fma.f32(float %dl2, float %nk22, float %u1_s2)
  %u2_s3 = call float @llvm.fma.f32(float %dl2, float %nk23, float %u1_s3)

  ; --- Query read (after step u = 2, scale = 1/sqrt(128)) ---
  ; Skip query read completely in replay mode (%out == null)!
  %has_o = icmp ne ptr addrspace(1) %out, null
  br i1 %has_o, label %do_q, label %tbody_end

do_q:
  %q_o   = add i64 %mbase, %qh_o
  %pq    = getelementptr inbounds float, ptr addrspace(1) %mixed, i64 %q_o
  %qv    = load <4 x float>, ptr addrspace(1) %pq, align 16
  %q0    = extractelement <4 x float> %qv, i32 0
  %q1    = extractelement <4 x float> %qv, i32 1
  %q2    = extractelement <4 x float> %qv, i32 2
  %q3    = extractelement <4 x float> %qv, i32 3
  %qna   = fmul float %q0, %q0
  %qnb   = call float @llvm.fma.f32(float %q1, float %q1, float %qna)
  %qnc   = call float @llvm.fma.f32(float %q2, float %q2, float %qnb)
  %qnd   = call float @llvm.fma.f32(float %q3, float %q3, float %qnc)
  %qns   = call float @w32_sum(float %qnd)
  %qne   = fadd float %qns, 1.000000e-06
  %qnq   = call float @llvm.sqrt.f32(float %qne)
  %qni   = fdiv float 1.0, %qnq
  %nq0   = fmul float %q0, %qni
  %nq1   = fmul float %q1, %qni
  %nq2   = fmul float %q2, %qni
  %nq3   = fmul float %q3, %qni
  %ya    = fmul float %u2_s0, %nq0
  %yb    = call float @llvm.fma.f32(float %u2_s1, float %nq1, float %ya)
  %yc    = call float @llvm.fma.f32(float %u2_s2, float %nq2, float %yb)
  %yd    = call float @llvm.fma.f32(float %u2_s3, float %nq3, float %yc)
  %ys    = call float @w32_sum(float %yd)
  ; 1/sqrt(128) = 0.08838834764831845
  %ysc   = fmul float %ys, 0x3FB6A09E60000000
  br i1 %is_l0, label %wr_y, label %tbody_end

wr_y:
  %yo0 = mul i64 %t64, %y_str
  %yo  = add i64 %yo0, %gr
  %py  = getelementptr inbounds float, ptr addrspace(1) %out, i64 %yo
  store float %ysc, ptr addrspace(1) %py, align 4
  br label %tbody_end

tbody_end:
  ; save_state == 2: zero-snapshot ping-pong mode (only store final t=B-1 into %snap_state at done!)
  %not_pp = icmp ne i32 %save_state, 2
  %has_sn = icmp ne ptr addrspace(1) %snap_state, null
  %do_sn  = and i1 %has_sn, %not_pp
  br i1 %do_sn, label %wr_gsn, label %tbody_next

wr_gsn:
  %gso0 = mul i64 %t64, %gs_str
  %gso  = add i64 %gso0, %soff
  %pgs  = getelementptr inbounds float, ptr addrspace(1) %snap_state, i64 %gso
  %gs0  = insertelement <4 x float> undef, float %u2_s0, i32 0
  %gs1  = insertelement <4 x float> %gs0,  float %u2_s1, i32 1
  %gs2  = insertelement <4 x float> %gs1,  float %u2_s2, i32 2
  %gs3  = insertelement <4 x float> %gs2,  float %u2_s3, i32 3
  store <4 x float> %gs3, ptr addrspace(1) %pgs, align 16
  br label %tbody_next

tbody_next:
  %tn = add i32 %t, 1
  br label %tloop

done:
  %sv = icmp ne i32 %save_state, 0
  br i1 %sv, label %st_sv, label %exit

st_sv:
  %o0 = insertelement <4 x float> undef, float %s0, i32 0
  %o1 = insertelement <4 x float> %o0,   float %s1, i32 1
  %o2 = insertelement <4 x float> %o1,   float %s2, i32 2
  %o3 = insertelement <4 x float> %o2,   float %s3, i32 3
  %sv_pp = icmp eq i32 %save_state, 2
  %palt  = getelementptr float, ptr addrspace(1) %snap_state, i64 %soff
  %pdst  = select i1 %sv_pp, ptr addrspace(1) %palt, ptr addrspace(1) %pst
  store <4 x float> %o3, ptr addrspace(1) %pdst, align 16
  br label %exit

exit:
  ret void
}

; ============================================================================
; 12. nano_gdp_gate_norm_w32 — Fused out * silu(gate) + per-head 64-dim RMSNorm * ssm_norm
;     Grid: (B * 24) * 32, WG: 32 (2 floats/lane, ZERO LDS!)
; ============================================================================
define amdgpu_kernel void @nano_gdp_gate_norm_w32(
    ptr addrspace(1) noalias %out_io,
    ptr addrspace(1) noalias readonly %gate_in,
    ptr addrspace(1) noalias readonly %ssm_norm,
    i32 %B,
    float %eps,
    i32 %n_heads) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %tot  = mul i32 %B, %n_heads
  %ok   = icmp ult i32 %gid, %tot
  br i1 %ok, label %work, label %exit

work:
  %b    = udiv i32 %gid, %n_heads
  %h    = urem i32 %gid, %n_heads
  %nh64 = zext i32 %n_heads to i64
  %y_s  = shl i64 %nh64, 6
  %g_s  = mul i64 %nh64, 768
  %b64  = zext i32 %b to i64
  %h64  = zext i32 %h to i64
  %l64  = zext i32 %lane to i64
  %i0   = shl i64 %l64, 1
  %i1   = or i64 %i0, 1
  %ho   = shl i64 %h64, 6
  %n0   = add i64 %ho, %i0
  %n1   = add i64 %ho, %i1
  %bo   = mul i64 %b64, %y_s
  %o0   = add i64 %bo, %n0
  %o1   = add i64 %bo, %n1
  %gbo  = mul i64 %b64, %g_s
  %go0  = add i64 %gbo, %n0
  %go1  = add i64 %gbo, %n1

  %po0  = getelementptr inbounds float, ptr addrspace(1) %out_io, i64 %o0
  %po1  = getelementptr inbounds float, ptr addrspace(1) %out_io, i64 %o1
  %pg0  = getelementptr inbounds float, ptr addrspace(1) %gate_in, i64 %go0
  %pg1  = getelementptr inbounds float, ptr addrspace(1) %gate_in, i64 %go1
  %pn0  = getelementptr inbounds float, ptr addrspace(1) %ssm_norm, i64 %n0
  %pn1  = getelementptr inbounds float, ptr addrspace(1) %ssm_norm, i64 %n1

  %x0   = load float, ptr addrspace(1) %po0, align 4
  %x1   = load float, ptr addrspace(1) %po1, align 4
  %g0   = load float, ptr addrspace(1) %pg0, align 4
  %g1   = load float, ptr addrspace(1) %pg1, align 4
  %sg0  = call float @silu_f32(float %g0)
  %sg1  = call float @silu_f32(float %g1)
  %v0   = fmul float %x0, %sg0
  %v1   = fmul float %x1, %sg1

  %sq0  = fmul float %v0, %v0
  %sq1  = call float @llvm.fma.f32(float %v1, float %v1, float %sq0)
  %ss   = call float @w32_sum(float %sq1)
  %ms   = fmul float %ss, 1.562500e-02 ; 1/64
  %mse  = fadd float %ms, %eps
  %sq   = call float @llvm.sqrt.f32(float %mse)
  %inv  = fdiv float 1.0, %sq

  %nw0  = load float, ptr addrspace(1) %pn0, align 4
  %nw1  = load float, ptr addrspace(1) %pn1, align 4
  %r0a  = fmul float %v0, %inv
  %r0   = fmul float %r0a, %nw0
  %r1a  = fmul float %v1, %inv
  %r1   = fmul float %r1a, %nw1
  store float %r0, ptr addrspace(1) %po0, align 4
  store float %r1, ptr addrspace(1) %po1, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 13. nano_kv_store_f16_w32 — Store K[B,256], V[B,256], IK[B,128] -> FP16 caches
;     Grid: B * 256, WG: 256
; ============================================================================
define amdgpu_kernel void @nano_kv_store_f16_w32(
    ptr addrspace(1) noalias readonly %k_in,
    ptr addrspace(1) noalias readonly %v_in,
    ptr addrspace(1) noalias readonly %ik_in,
    ptr addrspace(1) noalias writeonly %k_cache,
    ptr addrspace(1) noalias writeonly %v_cache,
    ptr addrspace(1) noalias writeonly %ik_cache,
    i32 %pos,
    i32 %B) #4 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %b   = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok  = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %exit

work:
  %b64 = zext i32 %b to i64
  %i64 = zext i32 %tid to i64
  %p   = add i32 %pos, %b
  %p64 = zext i32 %p to i64

  %s256 = shl i64 %b64, 8
  %si   = add i64 %s256, %i64
  %d256 = shl i64 %p64, 8
  %di   = add i64 %d256, %i64

  %pk   = getelementptr inbounds float, ptr addrspace(1) %k_in, i64 %si
  %pv   = getelementptr inbounds float, ptr addrspace(1) %v_in, i64 %si
  %kv   = load float, ptr addrspace(1) %pk, align 4
  %vv   = load float, ptr addrspace(1) %pv, align 4
  %kh   = fptrunc float %kv to half
  %vh   = fptrunc float %vv to half
  %pkc  = getelementptr inbounds half, ptr addrspace(1) %k_cache, i64 %di
  %pvc  = getelementptr inbounds half, ptr addrspace(1) %v_cache, i64 %di
  store half %kh, ptr addrspace(1) %pkc, align 2
  store half %vh, ptr addrspace(1) %pvc, align 2

  %lt128 = icmp ult i32 %tid, 128
  br i1 %lt128, label %do_ik, label %exit

do_ik:
  %s128 = shl i64 %b64, 7
  %sik  = add i64 %s128, %i64
  %d128 = shl i64 %p64, 7
  %dik  = add i64 %d128, %i64
  %pik  = getelementptr inbounds float, ptr addrspace(1) %ik_in, i64 %sik
  %ikv  = load float, ptr addrspace(1) %pik, align 4
  %ikh  = fptrunc float %ikv to half
  %pikc = getelementptr inbounds half, ptr addrspace(1) %ik_cache, i64 %dik
  store half %ikh, ptr addrspace(1) %pikc, align 2
  br label %exit

exit:
  ret void
}

; ============================================================================
; 14. nano_indexer_score_w32 — Lightning Indexer (4 heads x 128 dim, ReLU dot)
;     score[b, p] = sum_{h=0..3} max(0, dot(iq[b, h], ik_cache[p])) * iw[b, h]
;     Grid: (B * ((n_kv + 3) / 4)) * 128, WG: 128 (4 positions/WG)
; ============================================================================
define amdgpu_kernel void @nano_indexer_score_w32(
    ptr addrspace(1) noalias readonly %iq,
    ptr addrspace(1) noalias readonly %iw,
    ptr addrspace(1) noalias readonly %ik_cache,
    ptr addrspace(1) noalias writeonly %scores,
    i32 %pos,
    i32 %B,
    i32 %n_kv) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %nwg   = add i32 %n_kv, 3
  %nwgp  = lshr i32 %nwg, 2
  %b     = udiv i32 %gid, %nwgp
  %pg    = urem i32 %gid, %nwgp
  %p0    = shl i32 %pg, 2
  %p     = add i32 %p0, %wave
  %okb   = icmp ult i32 %b, %B
  %okp   = icmp ult i32 %p, %n_kv
  %ok    = and i1 %okb, %okp
  br i1 %ok, label %work, label %exit

work:
  %b64   = zext i32 %b to i64
  %p64   = zext i32 %p to i64
  %nkv64 = zext i32 %n_kv to i64
  %lim   = add i32 %pos, %b
  %vis   = icmp ule i32 %p, %lim
  %is0   = icmp eq i32 %lane, 0
  br i1 %vis, label %comp, label %mask_out

mask_out:
  br i1 %is0, label %st_neg, label %exit

st_neg:
  %sb0 = mul i64 %b64, %nkv64
  %si0 = add i64 %sb0, %p64
  %ps0 = getelementptr inbounds float, ptr addrspace(1) %scores, i64 %si0
  store float -1.000000e+30, ptr addrspace(1) %ps0, align 4
  br label %exit

comp:
  %l4   = shl i32 %lane, 2
  %l4_6 = zext i32 %l4 to i64
  %koff0 = shl i64 %p64, 7
  %koff  = add i64 %koff0, %l4_6
  %pk    = getelementptr inbounds half, ptr addrspace(1) %ik_cache, i64 %koff
  %kh4   = load <4 x half>, ptr addrspace(1) %pk, align 8
  %kf4   = fpext <4 x half> %kh4 to <4 x float>
  %k0    = extractelement <4 x float> %kf4, i32 0
  %k1    = extractelement <4 x float> %kf4, i32 1
  %k2    = extractelement <4 x float> %kf4, i32 2
  %k3    = extractelement <4 x float> %kf4, i32 3

  %qb0   = shl i64 %b64, 9 ; b * 512
  %wb0   = shl i64 %b64, 2 ; b * 4
  br label %hloop

hloop:
  %h   = phi i32   [ 0, %comp ], [ %hn, %hbody ]
  %tot = phi float [ 0.0, %comp ], [ %totn, %hbody ]
  %hc  = icmp ult i32 %h, 4
  br i1 %hc, label %hbody, label %hdone

hbody:
  %h64  = zext i32 %h to i64
  %h128 = shl i64 %h64, 7
  %qo0  = add i64 %qb0, %h128
  %qo   = add i64 %qo0, %l4_6
  %pq   = getelementptr inbounds float, ptr addrspace(1) %iq, i64 %qo
  %qf4  = load <4 x float>, ptr addrspace(1) %pq, align 16
  %q0   = extractelement <4 x float> %qf4, i32 0
  %q1   = extractelement <4 x float> %qf4, i32 1
  %q2   = extractelement <4 x float> %qf4, i32 2
  %q3   = extractelement <4 x float> %qf4, i32 3
  %da   = fmul float %q0, %k0
  %db   = call float @llvm.fma.f32(float %q1, float %k1, float %da)
  %dc   = call float @llvm.fma.f32(float %q2, float %k2, float %db)
  %dd   = call float @llvm.fma.f32(float %q3, float %k3, float %dc)
  %dot  = call float @w32_sum(float %dd)
  %rel  = call float @llvm.maxnum.f32(float %dot, float 0.0)
  %wo   = add i64 %wb0, %h64
  %pw   = getelementptr inbounds float, ptr addrspace(1) %iw, i64 %wo
  %wv   = load float, ptr addrspace(1) %pw, align 4
  %totn = call float @llvm.fma.f32(float %rel, float %wv, float %tot)
  %hn   = add i32 %h, 1
  br label %hloop

hdone:
  br i1 %is0, label %st_sc, label %exit

st_sc:
  %sb1 = mul i64 %b64, %nkv64
  %si1 = add i64 %sb1, %p64
  %ps1 = getelementptr inbounds float, ptr addrspace(1) %scores, i64 %si1
  store float %tot, ptr addrspace(1) %ps1, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 15. nano_mqa_attn_w32 — Online-Softmax Flash MQA (16 Q heads, 1 KV head, D=256)
;     Supports dense causal (n_sel == 0) AND sparse top-K (n_sel > 0, topk_idx).
;     Grid: (B * 16) * 32, WG: 32 (8 floats/lane, ZERO LDS!)
; ============================================================================
define amdgpu_kernel void @nano_mqa_attn_w32(
    ptr addrspace(1) noalias readonly %q,
    ptr addrspace(1) noalias readonly %k_cache,
    ptr addrspace(1) noalias readonly %v_cache,
    ptr addrspace(1) noalias readonly %topk_idx,
    ptr addrspace(1) noalias writeonly %out,
    i32 %pos,
    i32 %B,
    i32 %n_sel,
    i32 %topk_stride,
    i32 %n_heads) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %tot  = mul i32 %B, %n_heads
  %ok   = icmp ult i32 %gid, %tot
  br i1 %ok, label %prep, label %exit

prep:
  %b    = udiv i32 %gid, %n_heads
  %h    = urem i32 %gid, %n_heads
  %b64  = zext i32 %b to i64
  %h64  = zext i32 %h to i64
  %nh64 = zext i32 %n_heads to i64
  %q_s  = shl i64 %nh64, 8
  %l8   = shl i32 %lane, 3
  %l8_6 = zext i32 %l8 to i64

  %qb0  = mul i64 %b64, %q_s ; b * (n_heads * 256)
  %qh0  = shl i64 %h64, 8  ; h * 256
  %qo0  = add i64 %qb0, %qh0
  %qo   = add i64 %qo0, %l8_6
  %pq0  = getelementptr inbounds float, ptr addrspace(1) %q, i64 %qo
  %pq1  = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 4
  %qa   = load <4 x float>, ptr addrspace(1) %pq0, align 16
  %qb   = load <4 x float>, ptr addrspace(1) %pq1, align 16
  %q0   = extractelement <4 x float> %qa, i32 0
  %q1   = extractelement <4 x float> %qa, i32 1
  %q2   = extractelement <4 x float> %qa, i32 2
  %q3   = extractelement <4 x float> %qa, i32 3
  %q4   = extractelement <4 x float> %qb, i32 0
  %q5   = extractelement <4 x float> %qb, i32 1
  %q6   = extractelement <4 x float> %qb, i32 2
  %q7   = extractelement <4 x float> %qb, i32 3

  %d_lim   = add i32 %pos, %b
  %d_cnt   = add i32 %d_lim, 1
  %has_sp  = icmp ugt i32 %n_sel, 0
  %need_sp = icmp ugt i32 %d_cnt, %n_sel
  %is_sp   = and i1 %has_sp, %need_sp
  %cnt     = select i1 %is_sp, i32 %n_sel, i32 %d_cnt
  %ts64  = zext i32 %topk_stride to i64
  %tb0   = mul i64 %b64, %ts64
  br label %ploop

ploop:
  %idx = phi i32   [ 0, %prep ],           [ %idx_n, %pstep ]
  %m   = phi float [ -1.000000e+30, %prep ], [ %m_new, %pstep ]
  %l   = phi float [ 0.0, %prep ],         [ %l_new, %pstep ]
  %o0  = phi float [ 0.0, %prep ],         [ %o0_n, %pstep ]
  %o1  = phi float [ 0.0, %prep ],         [ %o1_n, %pstep ]
  %o2  = phi float [ 0.0, %prep ],         [ %o2_n, %pstep ]
  %o3  = phi float [ 0.0, %prep ],         [ %o3_n, %pstep ]
  %o4  = phi float [ 0.0, %prep ],         [ %o4_n, %pstep ]
  %o5  = phi float [ 0.0, %prep ],         [ %o5_n, %pstep ]
  %o6  = phi float [ 0.0, %prep ],         [ %o6_n, %pstep ]
  %o7  = phi float [ 0.0, %prep ],         [ %o7_n, %pstep ]
  %pc  = icmp ult i32 %idx, %cnt
  br i1 %pc, label %pbody, label %pdone

pbody:
  br i1 %is_sp, label %rd_sp, label %puse

rd_sp:
  %i64  = zext i32 %idx to i64
  %ti   = add i64 %tb0, %i64
  %pti  = getelementptr inbounds i32, ptr addrspace(1) %topk_idx, i64 %ti
  %p_sp = load i32, ptr addrspace(1) %pti, align 4
  br label %puse

puse:
  %p_val = phi i32 [ %p_sp, %rd_sp ], [ %idx, %pbody ]
  %p64   = zext i32 %p_val to i64
  %p256  = shl i64 %p64, 8
  %ko    = add i64 %p256, %l8_6
  %pk0   = getelementptr inbounds half, ptr addrspace(1) %k_cache, i64 %ko
  %pk1   = getelementptr inbounds half, ptr addrspace(1) %pk0, i64 4
  %kha   = load <4 x half>, ptr addrspace(1) %pk0, align 8
  %khb   = load <4 x half>, ptr addrspace(1) %pk1, align 8
  %ka    = fpext <4 x half> %kha to <4 x float>
  %kb    = fpext <4 x half> %khb to <4 x float>
  %k0    = extractelement <4 x float> %ka, i32 0
  %k1    = extractelement <4 x float> %ka, i32 1
  %k2    = extractelement <4 x float> %ka, i32 2
  %k3    = extractelement <4 x float> %ka, i32 3
  %k4    = extractelement <4 x float> %kb, i32 0
  %k5    = extractelement <4 x float> %kb, i32 1
  %k6    = extractelement <4 x float> %kb, i32 2
  %k7    = extractelement <4 x float> %kb, i32 3

  %s0 = fmul float %q0, %k0
  %s1 = call float @llvm.fma.f32(float %q1, float %k1, float %s0)
  %s2 = call float @llvm.fma.f32(float %q2, float %k2, float %s1)
  %s3 = call float @llvm.fma.f32(float %q3, float %k3, float %s2)
  %s4 = call float @llvm.fma.f32(float %q4, float %k4, float %s3)
  %s5 = call float @llvm.fma.f32(float %q5, float %k5, float %s4)
  %s6 = call float @llvm.fma.f32(float %q6, float %k6, float %s5)
  %s7 = call float @llvm.fma.f32(float %q7, float %k7, float %s6)
  %dt = call float @w32_sum(float %s7)
  %sc = fmul float %dt, 6.250000e-02 ; 1/sqrt(256)

  %m_new = call float @llvm.maxnum.f32(float %m, float %sc)
  %dm    = fsub float %m, %m_new
  %ds    = fsub float %sc, %m_new
  %al    = call float @exp_f32(float %dm)
  %pw    = call float @exp_f32(float %ds)
  %l_new = call float @llvm.fma.f32(float %l, float %al, float %pw)

  %pv0   = getelementptr inbounds half, ptr addrspace(1) %v_cache, i64 %ko
  %pv1   = getelementptr inbounds half, ptr addrspace(1) %pv0, i64 4
  %vha   = load <4 x half>, ptr addrspace(1) %pv0, align 8
  %vhb   = load <4 x half>, ptr addrspace(1) %pv1, align 8
  %va    = fpext <4 x half> %vha to <4 x float>
  %vb    = fpext <4 x half> %vhb to <4 x float>
  %v0    = extractelement <4 x float> %va, i32 0
  %v1    = extractelement <4 x float> %va, i32 1
  %v2    = extractelement <4 x float> %va, i32 2
  %v3    = extractelement <4 x float> %va, i32 3
  %v4    = extractelement <4 x float> %vb, i32 0
  %v5    = extractelement <4 x float> %vb, i32 1
  %v6    = extractelement <4 x float> %vb, i32 2
  %v7    = extractelement <4 x float> %vb, i32 3

  %r0   = fmul float %o0, %al
  %o0_n = call float @llvm.fma.f32(float %pw, float %v0, float %r0)
  %r1   = fmul float %o1, %al
  %o1_n = call float @llvm.fma.f32(float %pw, float %v1, float %r1)
  %r2   = fmul float %o2, %al
  %o2_n = call float @llvm.fma.f32(float %pw, float %v2, float %r2)
  %r3   = fmul float %o3, %al
  %o3_n = call float @llvm.fma.f32(float %pw, float %v3, float %r3)
  %r4   = fmul float %o4, %al
  %o4_n = call float @llvm.fma.f32(float %pw, float %v4, float %r4)
  %r5   = fmul float %o5, %al
  %o5_n = call float @llvm.fma.f32(float %pw, float %v5, float %r5)
  %r6   = fmul float %o6, %al
  %o6_n = call float @llvm.fma.f32(float %pw, float %v6, float %r6)
  %r7   = fmul float %o7, %al
  %o7_n = call float @llvm.fma.f32(float %pw, float %v7, float %r7)
  br label %pstep

pstep:
  %idx_n = add i32 %idx, 1
  br label %ploop

pdone:
  %inv = fdiv float 1.0, %l
  %f0  = fmul float %o0, %inv
  %f1  = fmul float %o1, %inv
  %f2  = fmul float %o2, %inv
  %f3  = fmul float %o3, %inv
  %f4  = fmul float %o4, %inv
  %f5  = fmul float %o5, %inv
  %f6  = fmul float %o6, %inv
  %f7  = fmul float %o7, %inv
  %va0 = insertelement <4 x float> undef, float %f0, i32 0
  %va1 = insertelement <4 x float> %va0,  float %f1, i32 1
  %va2 = insertelement <4 x float> %va1,  float %f2, i32 2
  %va3 = insertelement <4 x float> %va2,  float %f3, i32 3
  %vb0 = insertelement <4 x float> undef, float %f4, i32 0
  %vb1 = insertelement <4 x float> %vb0,  float %f5, i32 1
  %vb2 = insertelement <4 x float> %vb1,  float %f6, i32 2
  %vb3 = insertelement <4 x float> %vb2,  float %f7, i32 3
  %po0 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %qo
  %po1 = getelementptr inbounds float, ptr addrspace(1) %po0, i64 4
  store <4 x float> %va3, ptr addrspace(1) %po0, align 16
  store <4 x float> %vb3, ptr addrspace(1) %po1, align 16
  br label %exit

exit:
  ret void
}

; ============================================================================
; 16. nano_relu_sqr_w32 — In-place soft-capped squared ReLU (16*tanh(x/16))^2
;     Grid: ((N + 255) / 256) * 256, WG: 256
; ============================================================================
define amdgpu_kernel void @nano_relu_sqr_w32(
    ptr addrspace(1) noalias %x_io,
    i32 %N) #4 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %g0  = shl i32 %gid, 8
  %idx = add i32 %g0, %tid
  %ok  = icmp ult i32 %idx, %N
  br i1 %ok, label %work, label %exit

work:
  %i64 = zext i32 %idx to i64
  %px  = getelementptr inbounds float, ptr addrspace(1) %x_io, i64 %i64
  %v   = load float, ptr addrspace(1) %px, align 4
  %y   = call float @softcap_relu_sqr(float %v)
  store float %y, ptr addrspace(1) %px, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 17. nano_router_topk10_w32 — On-GPU 512-expert Sigmoid + Score Bias + Top-10 + Norm * 3.16
;     Grid: B * 32, WG: 32 (1 Wave32 per token, 16 experts/lane via tiny scratch? No, in-place!)
;     Uses logits[B, 512] -> writes eids[B, 10] (i32) & ews[B, 10] (f32).
;     Mutates a scratch buffer sc_buf[B, 512] so logits stays clean (or pass logits as sc_buf).
; ============================================================================
define amdgpu_kernel void @nano_router_topk10_w32(
    ptr addrspace(1) noalias %logits_io,
    ptr addrspace(1) noalias readonly %bias,
    ptr addrspace(1) noalias writeonly %out_eids,
    ptr addrspace(1) noalias writeonly %out_ews,
    i32 %B,
    float %w_scale) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %b    = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok   = icmp ult i32 %b, %B
  br i1 %ok, label %prep, label %exit

prep:
  %b64  = zext i32 %b to i64
  %b512 = shl i64 %b64, 9
  %b10  = mul i64 %b64, 10
  %lp   = getelementptr inbounds float, ptr addrspace(1) %logits_io, i64 %b512
  %ep   = getelementptr inbounds i32,   ptr addrspace(1) %out_eids,  i64 %b10
  %wp   = getelementptr inbounds float, ptr addrspace(1) %out_ews,   i64 %b10
  %is0  = icmp eq i32 %lane, 0

  ; Pass 0: compute probs = sigmoid(logits) in-place? We need BOTH probs and (probs + bias)!
  ; Store probs in logits_io[0..511] (overwrite), and compute sel = probs + bias on the fly each pass!
  ; Wait: masking winner -> set logits_io[winner] = -1e30f! (since bias is O(1), -1e30 + bias = -1e30!)
  br label %sig_loop

sig_loop:
  %si = phi i32 [ %lane, %prep ], [ %sin, %sig_body ]
  %sc = icmp ult i32 %si, 512
  br i1 %sc, label %sig_body, label %kloop_init

sig_body:
  %si64 = zext i32 %si to i64
  %pl   = getelementptr inbounds float, ptr addrspace(1) %lp, i64 %si64
  %pb0  = getelementptr inbounds float, ptr addrspace(1) %bias, i64 %si64
  %lv   = load float, ptr addrspace(1) %pl, align 4
  %bs0  = load float, ptr addrspace(1) %pb0, align 4
  %pv   = call float @sig_f32(float %lv)
  %sv0  = fadd float %pv, %bs0
  %plp  = getelementptr inbounds [512 x float], ptr addrspace(3) @lds_r_prob, i64 0, i64 %si64
  %pls  = getelementptr inbounds [512 x float], ptr addrspace(3) @lds_r_sel,  i64 0, i64 %si64
  store float %pv,  ptr addrspace(3) %plp, align 4
  store float %sv0, ptr addrspace(3) %pls, align 4
  %sin  = add i32 %si, 32
  br label %sig_loop

kloop_init:
  br label %kloop

kloop:
  %k    = phi i32   [ 0, %kloop_init ], [ %kn, %knext ]
  %wsum = phi float [ 0.0, %kloop_init ], [ %wsum_n, %knext ]
  %kc   = icmp ult i32 %k, 10
  br i1 %kc, label %scan_init, label %norm_init

scan_init:
  br label %scan

scan:
  %i    = phi i32   [ %lane, %scan_init ], [ %in, %scan_body ]
  %bv   = phi float [ -1.000000e+30, %scan_init ], [ %bv_n, %scan_body ]
  %bi   = phi i32   [ 0, %scan_init ], [ %bi_n, %scan_body ]
  %ic   = icmp ult i32 %i, 512
  br i1 %ic, label %scan_body, label %wred

scan_body:
  %i64  = zext i32 %i to i64
  %pls2 = getelementptr inbounds [512 x float], ptr addrspace(3) @lds_r_sel, i64 0, i64 %i64
  %sv2  = load float, ptr addrspace(3) %pls2, align 4
  %gt   = fcmp ogt float %sv2, %bv
  %bv_n = select i1 %gt, float %sv2, float %bv
  %bi_n = select i1 %gt, i32 %i,     i32 %bi
  %in   = add i32 %i, 32
  br label %scan

wred:
  %gmax = call float @w32_max(float %bv)
  %eqm  = fcmp oeq float %bv, %gmax
  %cand = select i1 %eqm, i32 %bi, i32 9999
  %c1   = call i32 @llvm.amdgcn.ds.swizzle(i32 %cand, i32 1055)
  %m1   = call i32 @llvm.umin.i32(i32 %cand, i32 %c1)
  %c2   = call i32 @llvm.amdgcn.ds.swizzle(i32 %m1, i32 2079)
  %m2   = call i32 @llvm.umin.i32(i32 %m1, i32 %c2)
  %c4   = call i32 @llvm.amdgcn.ds.swizzle(i32 %m2, i32 4127)
  %m4   = call i32 @llvm.umin.i32(i32 %m2, i32 %c4)
  %c8   = call i32 @llvm.amdgcn.ds.swizzle(i32 %m4, i32 8223)
  %m8   = call i32 @llvm.umin.i32(i32 %m4, i32 %c8)
  %c16  = call i32 @llvm.amdgcn.permlanex16(i32 %m8, i32 %m8, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %win  = call i32 @llvm.umin.i32(i32 %m8, i32 %c16)

  %win64 = zext i32 %win to i64
  %pwl   = getelementptr inbounds [512 x float], ptr addrspace(3) @lds_r_prob, i64 0, i64 %win64
  %pws   = getelementptr inbounds [512 x float], ptr addrspace(3) @lds_r_sel,  i64 0, i64 %win64
  %win_p = load float, ptr addrspace(3) %pwl, align 4
  %wsum_n = fadd float %wsum, %win_p
  br i1 %is0, label %st_win, label %knext

st_win:
  store float -1.000000e+30, ptr addrspace(3) %pws, align 4
  %k64  = zext i32 %k to i64
  %pek  = getelementptr inbounds i32,   ptr addrspace(1) %ep, i64 %k64
  %pwk  = getelementptr inbounds float, ptr addrspace(1) %wp, i64 %k64
  store i32   %win,   ptr addrspace(1) %pek, align 4
  store float %win_p, ptr addrspace(1) %pwk, align 4
  br label %knext

knext:
  %kn = add i32 %k, 1
  br label %kloop

norm_init:
  ; Clamp wsum >= 6.103515625e-5f (2^-14), scale by w_scale / wsum
  %ws_c  = call float @llvm.maxnum.f32(float %wsum, float 6.103515625e-05)
  %mul_s = fdiv float %w_scale, %ws_c
  %lt10  = icmp ult i32 %lane, 10
  br i1 %lt10, label %wr_norm, label %exit

wr_norm:
  %l64   = zext i32 %lane to i64
  %pwn   = getelementptr inbounds float, ptr addrspace(1) %wp, i64 %l64
  %wn_v  = load float, ptr addrspace(1) %pwn, align 4
  %wn_f  = fmul float %wn_v, %mul_s
  store float %wn_f, ptr addrspace(1) %pwn, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 18. nano_moe_mxfp4_up_act_w32 — Routed MXFP4 up_exps[512, 4096, 768] + FUSED softcap_relu_sqr!
;     2 MXFP4 blocks (64 elems) per Wave32 iteration (nb = 24 -> 12 iterations!).
;     Grid: (B * 10 * 1024) * 128, WG: 128 (4 rows/WG)
; ============================================================================
define amdgpu_kernel void @nano_moe_mxfp4_up_act_w32(
    ptr addrspace(1) noalias readonly %W_exps,
    ptr addrspace(1) noalias readonly %lat_in,
    ptr addrspace(1) noalias readonly %eids,
    ptr addrspace(1) noalias writeonly %moe_h,
    i32 %B) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %rg    = and i32 %gid, 1023
  %bk    = lshr i32 %gid, 10
  %b     = udiv i32 %bk, 10
  %kslot = urem i32 %bk, 10
  %ok    = icmp ult i32 %b, %B
  br i1 %ok, label %prep, label %exit

prep:
  %row0  = shl i32 %rg, 2
  %row   = add i32 %row0, %wave
  %b64   = zext i32 %b to i64
  %bk64  = zext i32 %bk to i64
  %row64 = zext i32 %row to i64

  %peid  = getelementptr inbounds i32, ptr addrspace(1) %eids, i64 %bk64
  %eid   = load i32, ptr addrspace(1) %peid, align 4
  %eid64 = zext i32 %eid to i64
  ; exp_bytes = 4096 * 24 * 17 = 1,671,168; row_bytes = 24 * 17 = 408
  %eoff  = mul i64 %eid64, 1671168
  %roff  = mul i64 %row64, 408
  %w_off = add i64 %eoff, %roff
  %w_row = getelementptr inbounds i8, ptr addrspace(1) %W_exps, i64 %w_off

  %xoff  = mul i64 %b64, 768
  %x_row = getelementptr inbounds float, ptr addrspace(1) %lat_in, i64 %xoff

  ; 2 blocks/Wave32: lblk = lane >> 4 (0 or 1), lq = lane & 15 (0..15)
  %lblk  = lshr i32 %lane, 4
  %lq    = and i32 %lane, 15
  %qbo   = add i32 %lq, 1
  %qbo64 = zext i32 %qbo to i64
  %lq64  = zext i32 %lq to i64
  %lqhi  = add i64 %lq64, 16
  br label %loop

loop:
  %bi  = phi i32   [ %lblk, %prep ], [ %bi_n, %loop ]
  %acc = phi float [ 0.0, %prep ],   [ %acc2, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 17
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  %eb   = load i8, ptr addrspace(1) %blk, align 1
  %d    = call float @e8m0_to_f32(i8 %eb)
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qbo64
  %qb   = load i8, ptr addrspace(1) %pq, align 1
  %q32  = zext i8 %qb to i32
  %lo4  = and i32 %q32, 15
  %hi4  = lshr i32 %q32, 4
  %vlo  = call float @fp4_e2m1_to_f32(i32 %lo4)
  %vhi  = call float @fp4_e2m1_to_f32(i32 %hi4)
  %wlo  = fmul float %vlo, %d
  %whi  = fmul float %vhi, %d

  %k0   = shl i64 %bi64, 5
  %klo  = add i64 %k0, %lq64
  %khi  = add i64 %k0, %lqhi
  %pxlo = getelementptr inbounds float, ptr addrspace(1) %x_row, i64 %klo
  %pxhi = getelementptr inbounds float, ptr addrspace(1) %x_row, i64 %khi
  %xlo  = load float, ptr addrspace(1) %pxlo, align 4
  %xhi  = load float, ptr addrspace(1) %pxhi, align 4
  %acc1 = call float @llvm.fma.f32(float %wlo, float %xlo, float %acc)
  %acc2 = call float @llvm.fma.f32(float %whi, float %xhi, float %acc1)

  %bi_n = add i32 %bi, 2
  %more = icmp ult i32 %bi_n, 24
  br i1 %more, label %loop, label %red

red:
  %sum = call float @w32_sum(float %acc2)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %st, label %exit

st:
  %act = call float @softcap_relu_sqr(float %sum)
  %ho0 = shl i64 %bk64, 12 ; bk * 4096
  %ho  = add i64 %ho0, %row64
  %ph  = getelementptr inbounds float, ptr addrspace(1) %moe_h, i64 %ho
  store float %act, ptr addrspace(1) %ph, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 19. nano_moe_mxfp4_down_acc_w32 — Routed MXFP4 down_exps[512, 768, 4096] + FUSED 10-expert weighted sum!
;     2 MXFP4 blocks (64 elems) per Wave32 iteration (nb = 128 -> 64 iterations!).
;     Grid: (B * 192) * 128, WG: 128 (4 rows/WG -> 768 rows/token)
; ============================================================================
define amdgpu_kernel void @nano_moe_mxfp4_down_acc_w32(
    ptr addrspace(1) noalias readonly %W_exps,
    ptr addrspace(1) noalias readonly %moe_h,
    ptr addrspace(1) noalias readonly %eids,
    ptr addrspace(1) noalias readonly %ews,
    ptr addrspace(1) noalias writeonly %lat_acc,
    i32 %B) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %b    = udiv i32 %gid, 192
  %rg   = urem i32 %gid, 192
  %ok   = icmp ult i32 %b, %B
  br i1 %ok, label %prep, label %exit

prep:
  %row0  = shl i32 %rg, 2
  %row   = add i32 %row0, %wave
  %b64   = zext i32 %b to i64
  %row64 = zext i32 %row to i64
  ; row_bytes = 128 * 17 = 2176; exp_bytes = 768 * 2176 = 1,671,168
  %roff  = mul i64 %row64, 2176
  %b10   = mul i64 %b64, 10
  %lblk  = lshr i32 %lane, 4
  %lq    = and i32 %lane, 15
  %qbo   = add i32 %lq, 1
  %qbo64 = zext i32 %qbo to i64
  %lq64  = zext i32 %lq to i64
  %lqhi  = add i64 %lq64, 16
  br label %kloop

kloop:
  %ks  = phi i32   [ 0, %prep ], [ %ks_n, %knext ]
  %tot = phi float [ 0.0, %prep ], [ %tot_n, %knext ]
  %kc  = icmp ult i32 %ks, 10
  br i1 %kc, label %kprep, label %done

kprep:
  %ks64  = zext i32 %ks to i64
  %bk64  = add i64 %b10, %ks64
  %peid  = getelementptr inbounds i32,   ptr addrspace(1) %eids, i64 %bk64
  %pew   = getelementptr inbounds float, ptr addrspace(1) %ews,  i64 %bk64
  %eid   = load i32,   ptr addrspace(1) %peid, align 4
  %ew    = load float, ptr addrspace(1) %pew,  align 4
  %eid64 = zext i32 %eid to i64
  %eoff  = mul i64 %eid64, 1671168
  %woff  = add i64 %eoff, %roff
  %w_row = getelementptr inbounds i8, ptr addrspace(1) %W_exps, i64 %woff
  %hoff  = shl i64 %bk64, 12 ; bk * 4096
  %h_row = getelementptr inbounds float, ptr addrspace(1) %moe_h, i64 %hoff
  br label %bloop

bloop:
  %bi  = phi i32   [ %lblk, %kprep ], [ %bi_n, %bloop ]
  %acc = phi float [ 0.0, %kprep ],   [ %acc2, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 17
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  %eb   = load i8, ptr addrspace(1) %blk, align 1
  %d    = call float @e8m0_to_f32(i8 %eb)
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qbo64
  %qb   = load i8, ptr addrspace(1) %pq, align 1
  %q32  = zext i8 %qb to i32
  %lo4  = and i32 %q32, 15
  %hi4  = lshr i32 %q32, 4
  %vlo  = call float @fp4_e2m1_to_f32(i32 %lo4)
  %vhi  = call float @fp4_e2m1_to_f32(i32 %hi4)
  %wlo  = fmul float %vlo, %d
  %whi  = fmul float %vhi, %d

  %k0   = shl i64 %bi64, 5
  %klo  = add i64 %k0, %lq64
  %khi  = add i64 %k0, %lqhi
  %pxlo = getelementptr inbounds float, ptr addrspace(1) %h_row, i64 %klo
  %pxhi = getelementptr inbounds float, ptr addrspace(1) %h_row, i64 %khi
  %xlo  = load float, ptr addrspace(1) %pxlo, align 4
  %xhi  = load float, ptr addrspace(1) %pxhi, align 4
  %acc1 = call float @llvm.fma.f32(float %wlo, float %xlo, float %acc)
  %acc2 = call float @llvm.fma.f32(float %whi, float %xhi, float %acc1)

  %bi_n = add i32 %bi, 2
  %more = icmp ult i32 %bi_n, 128
  br i1 %more, label %bloop, label %knext

knext:
  %sum   = call float @w32_sum(float %acc2)
  %tot_n = call float @llvm.fma.f32(float %ew, float %sum, float %tot)
  %ks_n  = add i32 %ks, 1
  br label %kloop

done:
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %st, label %exit

st:
  %yo0 = mul i64 %b64, 768
  %yo  = add i64 %yo0, %row64
  %py  = getelementptr inbounds float, ptr addrspace(1) %lat_acc, i64 %yo
  store float %tot, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 20. nano_add_w32, nano_mtp_concat_w32, nano_argmax_w32
; ============================================================================
define amdgpu_kernel void @nano_add_w32(
    ptr addrspace(1) %dst,
    ptr addrspace(1) readonly %a,
    ptr addrspace(1) noalias readonly %b,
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
  %pa  = getelementptr inbounds float, ptr addrspace(1) %a, i64 %i64
  %pb  = getelementptr inbounds float, ptr addrspace(1) %b, i64 %i64
  %pd  = getelementptr inbounds float, ptr addrspace(1) %dst, i64 %i64
  %va  = load float, ptr addrspace(1) %pa, align 4
  %vb  = load float, ptr addrspace(1) %pb, align 4
  %s   = fadd float %va, %vb
  store float %s, ptr addrspace(1) %pd, align 4
  br label %exit

exit:
  ret void
}

define amdgpu_kernel void @nano_mtp_concat_w32(
    ptr addrspace(1) noalias readonly %e,
    ptr addrspace(1) noalias readonly %h,
    ptr addrspace(1) noalias writeonly %out,
    i32 %D,
    i32 %B) #4 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %g0  = shl i32 %gid, 8
  %idx = add i32 %g0, %tid
  %tot = mul i32 %B, %D
  %ok  = icmp ult i32 %idx, %tot
  br i1 %ok, label %work, label %exit

work:
  %b   = udiv i32 %idx, %D
  %d   = urem i32 %idx, %D
  %b64 = zext i32 %b to i64
  %d64 = zext i32 %d to i64
  %D64 = zext i32 %D to i64
  %i64 = zext i32 %idx to i64
  %pe  = getelementptr inbounds float, ptr addrspace(1) %e, i64 %i64
  %ph  = getelementptr inbounds float, ptr addrspace(1) %h, i64 %i64
  %ve  = load float, ptr addrspace(1) %pe, align 4
  %vh  = load float, ptr addrspace(1) %ph, align 4
  %D2  = shl i64 %D64, 1
  %bo  = mul i64 %b64, %D2
  %o0  = add i64 %bo, %d64
  %o1  = add i64 %o0, %D64
  %p0  = getelementptr inbounds float, ptr addrspace(1) %out, i64 %o0
  %p1  = getelementptr inbounds float, ptr addrspace(1) %out, i64 %o1
  store float %ve, ptr addrspace(1) %p0, align 4
  store float %vh, ptr addrspace(1) %p1, align 4
  br label %exit

exit:
  ret void
}

; Grid: B * 256, WG: 256 (8 Wave32s cooperatively argmax over V floats -> 1 i32/token!)
define amdgpu_kernel void @nano_argmax_w32(
    ptr addrspace(1) noalias readonly %logits,
    ptr addrspace(1) noalias writeonly %out_id,
    ptr addrspace(1) noalias writeonly %out_val,
    i32 %V,
    i32 %B,
    i32 %want_max) #4 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %b   = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok  = icmp ult i32 %b, %B
  br i1 %ok, label %prep, label %exit

prep:
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %b64  = zext i32 %b to i64
  %V64  = zext i32 %V to i64
  %bo   = mul i64 %b64, %V64
  %lp   = getelementptr inbounds float, ptr addrspace(1) %logits, i64 %bo
  br label %loop

loop:
  %i   = phi i32   [ %tid, %prep ],           [ %in, %body ]
  %bv  = phi float [ -1.000000e+30, %prep ],  [ %bvn, %body ]
  %bv2 = phi float [ -1.000000e+30, %prep ],  [ %bv2n, %body ]
  %bi  = phi i32   [ 0, %prep ],              [ %bin, %body ]
  %ic  = icmp ult i32 %i, %V
  br i1 %ic, label %body, label %wred

body:
  %i64  = zext i32 %i to i64
  %pl   = getelementptr inbounds float, ptr addrspace(1) %lp, i64 %i64
  %v    = load float, ptr addrspace(1) %pl, align 4
  %gt   = fcmp ogt float %v, %bv
  %gt2  = fcmp ogt float %v, %bv2
  %bvn  = select i1 %gt, float %v, float %bv
  %bv2a = select i1 %gt2, float %v, float %bv2
  %bv2n = select i1 %gt, float %bv, float %bv2a
  %bin  = select i1 %gt, i32 %i,   i32 %bi
  %in   = add i32 %i, 256
  br label %loop

wred:
  %wm   = call float @w32_max(float %bv)
  %eq   = fcmp oeq float %bv, %wm
  %cand = select i1 %eq, i32 %bi, i32 2147483647
  %c1   = call i32 @llvm.amdgcn.ds.swizzle(i32 %cand, i32 1055)
  %m1   = call i32 @llvm.umin.i32(i32 %cand, i32 %c1)
  %c2   = call i32 @llvm.amdgcn.ds.swizzle(i32 %m1, i32 2079)
  %m2   = call i32 @llvm.umin.i32(i32 %m1, i32 %c2)
  %c4   = call i32 @llvm.amdgcn.ds.swizzle(i32 %m2, i32 4127)
  %m4   = call i32 @llvm.umin.i32(i32 %m2, i32 %c4)
  %c8   = call i32 @llvm.amdgcn.ds.swizzle(i32 %m4, i32 8223)
  %m8   = call i32 @llvm.umin.i32(i32 %m4, i32 %c8)
  %c16  = call i32 @llvm.amdgcn.permlanex16(i32 %m8, i32 %m8, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %wi   = call i32 @llvm.umin.i32(i32 %m8, i32 %c16)
  %is_w = icmp eq i32 %bi, %wi
  %s2in = select i1 %is_w, float %bv2, float %bv
  %wm2  = call float @w32_max(float %s2in)
  %l0   = icmp eq i32 %lane, 0
  br i1 %l0, label %st_l, label %sy

st_l:
  %w64 = zext i32 %wave to i64
  %pv  = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v,  i64 0, i64 %w64
  %pv2 = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v2, i64 0, i64 %w64
  %pi  = getelementptr inbounds [8 x i32],   ptr addrspace(3) @lds_am_i,  i64 0, i64 %w64
  store float %wm,  ptr addrspace(3) %pv,  align 4
  store float %wm2, ptr addrspace(3) %pv2, align 4
  store i32   %wi,  ptr addrspace(3) %pi,  align 4
  br label %sy

sy:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %t0 = icmp eq i32 %tid, 0
  br i1 %t0, label %fin, label %exit

fin:
  br label %floop

floop:
  %k    = phi i32   [ 0, %fin ],              [ %kn, %fbody ]
  %fv   = phi float [ -1.000000e+30, %fin ],  [ %fvn, %fbody ]
  %fv2  = phi float [ -1.000000e+30, %fin ],  [ %fv2n, %fbody ]
  %fi   = phi i32   [ 0, %fin ],              [ %fin_i, %fbody ]
  %fc   = icmp ult i32 %k, 8
  br i1 %fc, label %fbody, label %fw

fbody:
  %k64   = zext i32 %k to i64
  %pvk   = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v,  i64 0, i64 %k64
  %pv2k  = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v2, i64 0, i64 %k64
  %pik   = getelementptr inbounds [8 x i32],   ptr addrspace(3) @lds_am_i,  i64 0, i64 %k64
  %vk    = load float, ptr addrspace(3) %pvk,  align 4
  %v2k   = load float, ptr addrspace(3) %pv2k, align 4
  %ik    = load i32,   ptr addrspace(3) %pik,  align 4
  %fg1   = fcmp ogt float %vk, %fv
  %feq   = fcmp oeq float %vk, %fv
  %flt   = icmp ult i32 %ik, %fi
  %ftie  = and i1 %feq, %flt
  %fg    = or i1 %fg1, %ftie
  %fvn   = select i1 %fg, float %vk, float %fv
  %fin_i = select i1 %fg, i32 %ik,  i32 %fi
  %f2a   = call float @llvm.maxnum.f32(float %fv, float %v2k)
  %f2b   = call float @llvm.maxnum.f32(float %fv2, float %vk)
  %fv2n  = select i1 %fg, float %f2a, float %f2b
  %kn    = add i32 %k, 1
  br label %floop

fw:
  %margin = fsub float %fv, %fv2
  %is_mv  = icmp ne i32 %want_max, 0
  %oval   = select i1 %is_mv, float %fv, float %margin
  %poi = getelementptr inbounds i32,   ptr addrspace(1) %out_id,  i64 %b64
  %pov = getelementptr inbounds float, ptr addrspace(1) %out_val, i64 %b64
  store i32   %fi,   ptr addrspace(1) %poi, align 4
  store float %oval, ptr addrspace(1) %pov, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 21. nano_idx_topk2048_w32 — Deterministic Zero-CPU-Sync GPU Radix Top-2048!
;     4-pass 8-bit MSB IEEE-754 order-preserving radix threshold + 1-pass
;     in-order ballot compaction -> 100% BIT-EXACT with select_topk_indexer_cpu
;     (tie-break by smaller pos, strictly ascending output positions!).
;     Grid: B * 256, WG: 256 (1.1 KiB LDS)
; ============================================================================
@lds_rk_hist = internal addrspace(3) global [256 x i32] undef, align 4
@lds_rk_wgt  = internal addrspace(3) global [8 x i32] undef, align 4
@lds_rk_weq  = internal addrspace(3) global [8 x i32] undef, align 4
@lds_rk_meta = internal addrspace(3) global [4 x i32] undef, align 4

define internal i32 @f32_to_ord_u32(float %v) alwaysinline {
  %isnan = fcmp uno float %v, %v
  %isz   = fcmp oeq float %v, 0.0
  %braw  = bitcast float %v to i32
  %b0    = select i1 %isz, i32 0, i32 %braw
  %neg   = icmp slt i32 %b0, 0
  %inv   = xor i32 %b0, -1
  %pos   = xor i32 %b0, -2147483648
  %ord   = select i1 %neg, i32 %inv, i32 %pos
  %res   = select i1 %isnan, i32 0, i32 %ord
  ret i32 %res
}

define amdgpu_kernel void @nano_idx_topk2048_w32(
    ptr addrspace(1) noalias readonly %scores,
    ptr addrspace(1) noalias writeonly %out_topk,
    i32 %pos,
    i32 %B,
    i32 %n_kv) #4 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %b     = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok_b  = icmp ult i32 %b, %B
  br i1 %ok_b, label %chk_n, label %exit

chk_n:
  %pb    = add i32 %pos, %b
  %n_val = add i32 %pb, 1
  %do_sp = icmp ugt i32 %n_val, 2048
  br i1 %do_sp, label %prep, label %exit

prep:
  %wave   = lshr i32 %tid, 5
  %lane   = and i32 %tid, 31
  %t64    = zext i32 %tid to i64
  %w64    = zext i32 %wave to i64
  %b64    = zext i32 %b to i64
  %nkv64  = zext i32 %n_kv to i64
  %sc_off = mul i64 %b64, %nkv64
  %sc_row = getelementptr inbounds float, ptr addrspace(1) %scores, i64 %sc_off
  %tk_off = shl i64 %b64, 11 ; b * 2048
  %tk_row = getelementptr inbounds i32, ptr addrspace(1) %out_topk, i64 %tk_off
  %is_t0  = icmp eq i32 %tid, 0
  %is_l0  = icmp eq i32 %lane, 0
  %one_l  = shl i32 1, %lane
  %lmask  = sub i32 %one_l, 1
  br i1 %is_t0, label %init_m, label %init_sy

init_m:
  %pm0 = getelementptr inbounds [4 x i32], ptr addrspace(3) @lds_rk_meta, i64 0, i64 0
  %pm1 = getelementptr inbounds [4 x i32], ptr addrspace(3) @lds_rk_meta, i64 0, i64 1
  %pm2 = getelementptr inbounds [4 x i32], ptr addrspace(3) @lds_rk_meta, i64 0, i64 2
  %pm3 = getelementptr inbounds [4 x i32], ptr addrspace(3) @lds_rk_meta, i64 0, i64 3
  store i32 0,    ptr addrspace(3) %pm0, align 4
  store i32 2048, ptr addrspace(3) %pm1, align 4
  store i32 0,    ptr addrspace(3) %pm2, align 4
  store i32 0,    ptr addrspace(3) %pm3, align 4
  br label %init_sy

init_sy:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br label %rpass

rpass:
  %pass  = phi i32 [ 0, %init_sy ], [ %pass_n, %rpass_end ]
  %pcond = icmp ult i32 %pass, 4
  br i1 %pcond, label %rp_zero, label %compact_prep

rp_zero:
  %phz = getelementptr inbounds [256 x i32], ptr addrspace(3) @lds_rk_hist, i64 0, i64 %t64
  store i32 0, ptr addrspace(3) %phz, align 4
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)

  %pmp   = getelementptr inbounds [4 x i32], ptr addrspace(3) @lds_rk_meta, i64 0, i64 0
  %pfx   = load i32, ptr addrspace(3) %pmp, align 4
  %p8    = shl i32 %pass, 3
  %shift = sub i32 24, %p8
  %isp0  = icmp eq i32 %pass, 0
  %sh_m  = add i32 %shift, 8
  %sh_s  = select i1 %isp0, i32 0, i32 %sh_m
  %mraw  = shl i32 -1, %sh_s
  %mask  = select i1 %isp0, i32 0, i32 %mraw
  br label %hloop

hloop:
  %hi  = phi i32 [ %tid, %rp_zero ], [ %hi_n, %hnext ]
  %hok = icmp ult i32 %hi, %n_val
  br i1 %hok, label %hbody, label %hdone

hbody:
  %hi64 = zext i32 %hi to i64
  %psc  = getelementptr inbounds float, ptr addrspace(1) %sc_row, i64 %hi64
  %sv   = load float, ptr addrspace(1) %psc, align 4
  %kv   = call i32 @f32_to_ord_u32(float %sv)
  %km   = and i32 %kv, %mask
  %mat  = icmp eq i32 %km, %pfx
  br i1 %mat, label %hinc, label %hnext

hinc:
  %ks   = lshr i32 %kv, %shift
  %bin  = and i32 %ks, 255
  %b64i = zext i32 %bin to i64
  %phb  = getelementptr inbounds [256 x i32], ptr addrspace(3) @lds_rk_hist, i64 0, i64 %b64i
  %oldh = atomicrmw add ptr addrspace(3) %phb, i32 1 monotonic
  br label %hnext

hnext:
  %hi_n = add i32 %hi, 256
  br label %hloop

hdone:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br i1 %is_t0, label %scan_init, label %rpass_end

scan_init:
  %pmn0  = getelementptr inbounds [4 x i32], ptr addrspace(3) @lds_rk_meta, i64 0, i64 1
  %need0 = load i32, ptr addrspace(3) %pmn0, align 4
  br label %scan_loop

scan_loop:
  %sb   = phi i32 [ 255, %scan_init ],    [ %sb_n, %scan_dec ]
  %need = phi i32 [ %need0, %scan_init ], [ %need_n, %scan_dec ]
  %sb64 = zext i32 %sb to i64
  %phsb = getelementptr inbounds [256 x i32], ptr addrspace(3) @lds_rk_hist, i64 0, i64 %sb64
  %cnt  = load i32, ptr addrspace(3) %phsb, align 4
  %hit  = icmp uge i32 %cnt, %need
  br i1 %hit, label %scan_found, label %scan_dec

scan_dec:
  %need_n = sub i32 %need, %cnt
  %sb_n   = sub i32 %sb, 1
  %sb_ok  = icmp ne i32 %sb, 0
  br i1 %sb_ok, label %scan_loop, label %scan_found

scan_found:
  %sb_sh  = shl i32 %sb, %shift
  %pfx_n  = or i32 %pfx, %sb_sh
  %pmp_w  = getelementptr inbounds [4 x i32], ptr addrspace(3) @lds_rk_meta, i64 0, i64 0
  %pmn_w  = getelementptr inbounds [4 x i32], ptr addrspace(3) @lds_rk_meta, i64 0, i64 1
  store i32 %pfx_n, ptr addrspace(3) %pmp_w, align 4
  store i32 %need,  ptr addrspace(3) %pmn_w, align 4
  br label %rpass_end

rpass_end:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %pass_n = add i32 %pass, 1
  br label %rpass

compact_prep:
  %pm_th   = getelementptr inbounds [4 x i32], ptr addrspace(3) @lds_rk_meta, i64 0, i64 0
  %pm_neq  = getelementptr inbounds [4 x i32], ptr addrspace(3) @lds_rk_meta, i64 0, i64 1
  %thresh  = load i32, ptr addrspace(3) %pm_th,  align 4
  %need_eq = load i32, ptr addrspace(3) %pm_neq, align 4
  br label %cloop

cloop:
  %base   = phi i32 [ 0, %compact_prep ], [ %base_n, %cnext ]
  %out_c  = phi i32 [ 0, %compact_prep ], [ %out_cn, %cnext ]
  %eq_tk  = phi i32 [ 0, %compact_prep ], [ %eq_tkn, %cnext ]
  %c_more = icmp ult i32 %base, %n_val
  %c_need = icmp ult i32 %out_c, 2048
  %c_go   = and i1 %c_more, %c_need
  br i1 %c_go, label %cbody, label %exit

cbody:
  %idx    = add i32 %base, %tid
  %in_v   = icmp ult i32 %idx, %n_val
  br i1 %in_v, label %cld, label %cmerge

cld:
  %idx64 = zext i32 %idx to i64
  %pscc  = getelementptr inbounds float, ptr addrspace(1) %sc_row, i64 %idx64
  %svc   = load float, ptr addrspace(1) %pscc, align 4
  %kvc   = call i32 @f32_to_ord_u32(float %svc)
  %gt_v  = icmp ugt i32 %kvc, %thresh
  %eq_v  = icmp eq  i32 %kvc, %thresh
  br label %cmerge

cmerge:
  %is_gt  = phi i1 [ %gt_v, %cld ], [ false, %cbody ]
  %is_eq  = phi i1 [ %eq_v, %cld ], [ false, %cbody ]
  %eq_m   = call i32 @llvm.amdgcn.ballot.i32(i1 %is_eq)
  %eq_wc  = call i32 @llvm.ctpop.i32(i32 %eq_m)
  %eq_lm  = and i32 %eq_m, %lmask
  %eq_inw = call i32 @llvm.ctpop.i32(i32 %eq_lm)
  br i1 %is_l0, label %st_weq, label %sy_weq

st_weq:
  %pweq = getelementptr inbounds [8 x i32], ptr addrspace(3) @lds_rk_weq, i64 0, i64 %w64
  store i32 %eq_wc, ptr addrspace(3) %pweq, align 4
  br label %sy_weq

sy_weq:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br label %eq_scan

eq_scan:
  %ew  = phi i32 [ 0, %sy_weq ], [ %ew_n, %eq_scan_b ]
  %epo = phi i32 [ 0, %sy_weq ], [ %epo_n, %eq_scan_b ]
  %eto = phi i32 [ 0, %sy_weq ], [ %eto_n, %eq_scan_b ]
  %ewc = icmp ult i32 %ew, 8
  br i1 %ewc, label %eq_scan_b, label %eq_done

eq_scan_b:
  %ew64  = zext i32 %ew to i64
  %pews  = getelementptr inbounds [8 x i32], ptr addrspace(3) @lds_rk_weq, i64 0, i64 %ew64
  %ewv   = load i32, ptr addrspace(3) %pews, align 4
  %ew_lt = icmp ult i32 %ew, %wave
  %ep_a  = add i32 %epo, %ewv
  %epo_n = select i1 %ew_lt, i32 %ep_a, i32 %epo
  %eto_n = add i32 %eto, %ewv
  %ew_n  = add i32 %ew, 1
  br label %eq_scan

eq_done:
  %eq_rk0 = add i32 %eq_tk, %epo
  %eq_rk  = add i32 %eq_rk0, %eq_inw
  %ok_eq  = icmp ult i32 %eq_rk, %need_eq
  %tk_eq  = and i1 %is_eq, %ok_eq
  %take   = or i1 %is_gt, %tk_eq

  %tk_m   = call i32 @llvm.amdgcn.ballot.i32(i1 %take)
  %tk_wc  = call i32 @llvm.ctpop.i32(i32 %tk_m)
  %tk_lm  = and i32 %tk_m, %lmask
  %tk_inw = call i32 @llvm.ctpop.i32(i32 %tk_lm)
  br i1 %is_l0, label %st_wtk, label %sy_wtk

st_wtk:
  %pwtk = getelementptr inbounds [8 x i32], ptr addrspace(3) @lds_rk_wgt, i64 0, i64 %w64
  store i32 %tk_wc, ptr addrspace(3) %pwtk, align 4
  br label %sy_wtk

sy_wtk:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br label %tk_scan

tk_scan:
  %tw  = phi i32 [ 0, %sy_wtk ], [ %tw_n, %tk_scan_b ]
  %tpo = phi i32 [ 0, %sy_wtk ], [ %tpo_n, %tk_scan_b ]
  %tto = phi i32 [ 0, %sy_wtk ], [ %tto_n, %tk_scan_b ]
  %twc = icmp ult i32 %tw, 8
  br i1 %twc, label %tk_scan_b, label %tk_done

tk_scan_b:
  %tw64  = zext i32 %tw to i64
  %ptws  = getelementptr inbounds [8 x i32], ptr addrspace(3) @lds_rk_wgt, i64 0, i64 %tw64
  %twv   = load i32, ptr addrspace(3) %ptws, align 4
  %tw_lt = icmp ult i32 %tw, %wave
  %tp_a  = add i32 %tpo, %twv
  %tpo_n = select i1 %tw_lt, i32 %tp_a, i32 %tpo
  %tto_n = add i32 %tto, %twv
  %tw_n  = add i32 %tw, 1
  br label %tk_scan

tk_done:
  br i1 %take, label %tk_wr, label %cnext

tk_wr:
  %dst0   = add i32 %out_c, %tpo
  %dst    = add i32 %dst0, %tk_inw
  %dst_ok = icmp ult i32 %dst, 2048
  br i1 %dst_ok, label %tk_st, label %cnext

tk_st:
  %dst64 = zext i32 %dst to i64
  %pdst  = getelementptr inbounds i32, ptr addrspace(1) %tk_row, i64 %dst64
  store i32 %idx, ptr addrspace(1) %pdst, align 4
  br label %cnext

cnext:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %out_cn = add i32 %out_c, %tto
  %eq_tka = add i32 %eq_tk, %eto
  %eq_ov  = icmp ugt i32 %eq_tka, %need_eq
  %eq_tkn = select i1 %eq_ov, i32 %need_eq, i32 %eq_tka
  %base_n = add i32 %base, 256
  br label %cloop

exit:
  ret void
}

; ============================================================================
; Intrinsic Declarations & Attributes
; ============================================================================
declare i32   @llvm.amdgcn.workitem.id.x() #2
declare i32   @llvm.amdgcn.workgroup.id.x() #2
declare i32   @llvm.amdgcn.ds.swizzle(i32, i32) #2
declare i32   @llvm.amdgcn.permlanex16(i32, i32, i32, i32, i1, i1) #2
declare i32   @llvm.amdgcn.perm(i32, i32, i32) #2
declare i32   @llvm.amdgcn.sudot4(i1, i32, i1, i32, i32, i1) #2
declare i32   @llvm.amdgcn.ballot.i32(i1) #2
declare i32   @llvm.ctpop.i32(i32) #2
declare float @llvm.amdgcn.rcp.f32(float) #2
declare void  @llvm.amdgcn.s.barrier()
declare float @llvm.fma.f32(float, float, float) #2
declare float @llvm.fabs.f32(float) #2
declare float @llvm.sqrt.f32(float) #2
declare float @llvm.exp2.f32(float) #2
declare float @llvm.log2.f32(float) #2
declare float @llvm.maxnum.f32(float, float) #2
declare float @llvm.minnum.f32(float, float) #2
declare float @llvm.rint.f32(float) #2
declare i32   @llvm.umin.i32(i32, i32) #2

attributes #0 = { "amdgpu-flat-work-group-size"="128,128" "amdgpu-waves-per-eu"="4,16" }
attributes #1 = { "amdgpu-flat-work-group-size"="32,32"   "amdgpu-waves-per-eu"="4,16" }
attributes #2 = { nounwind readnone speculatable willreturn }
attributes #4 = { "amdgpu-flat-work-group-size"="256,256" "amdgpu-waves-per-eu"="4,16" }
