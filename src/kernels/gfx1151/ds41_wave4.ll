; jaikooo-braid — Wave 4 Native Wave32 gfx1151 Kernels for DeepSeek-V4.1-Flash-1214 & Q2K-Q4K DSpark
; Ninmu Labs (London, UK) — MIT License
;
; Zero LDS, zero scratch spills (private_segment_fixed_size == 0):
;   1. ds41_gemv_f16_w32       — F16 GEMV (4 rows/WG, vec4 half loads — 1214 DSpark markov_w2)
;   2. ds41_gemm_f32_b5_w32    — F32 Batched B=1..5 GEMM (vec4 loads — 1214 F32 routers)
;   3. ds41_gemm_f32_b16_w32   — F32 Batched B=1..16 GEMM (vec4 loads — 1214 B=16 prefill routers)
;   4. ds41_gemm_q8_0_b16_w32  — Q8_0 Batched B=1..16 GEMM (1214 Q8_0 wq_a & wkv prefill)
;   5. ds41_gemm_q4k_b5_w32    — Q4_K Batched B=1..5 GEMM (4.58 GiB Q2K-Q4K DSpark dense layers)
;   6. ds41_gemm_q4k_grp_b5_w32— Q4_K Grouped Batched B=1..5 GEMM (Q2K-Q4K DSpark wo_a)
;   7. ds41_gemm_q2k_b5_w32    — Q2_K Masked Batched B=1..5 GEMM (Q2K-Q4K DSpark 128-expert MoE)

define internal float @w4_wave32_sum(float %val) alwaysinline {
  %i0 = bitcast float %val to i32
  %s1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i0, i32 1055)
  %f1 = bitcast i32 %s1 to float
  %v1 = fadd float %val, %f1
  %i1 = bitcast float %v1 to i32
  %s2 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i1, i32 2079)
  %f2 = bitcast i32 %s2 to float
  %v2 = fadd float %v1, %f2
  %i2 = bitcast float %v2 to i32
  %s4 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i2, i32 4127)
  %f4 = bitcast i32 %s4 to float
  %v4 = fadd float %v2, %f4
  %i4 = bitcast float %v4 to i32
  %s8 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i4, i32 8223)
  %f8 = bitcast i32 %s8 to float
  %v8 = fadd float %v4, %f8
  %i8 = bitcast float %v8 to i32
  %s16 = call i32 @llvm.amdgcn.permlanex16(i32 %i8, i32 %i8, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %f16 = bitcast i32 %s16 to float
  %v16 = fadd float %v8, %f16
  ret float %v16
}

define internal float @w4_load_f16(ptr addrspace(1) %p) alwaysinline {
  %b0 = load i8, ptr addrspace(1) %p, align 1
  %p1 = getelementptr inbounds i8, ptr addrspace(1) %p, i64 1
  %b1 = load i8, ptr addrspace(1) %p1, align 1
  %z0 = zext i8 %b0 to i16
  %z1 = zext i8 %b1 to i16
  %s1 = shl i16 %z1, 8
  %u  = or i16 %z0, %s1
  %h  = bitcast i16 %u to half
  %f  = fpext half %h to float
  ret float %f
}


; ============================================================================
; 1. ds41_gemv_f16_w32 — F16 GEMV (4 rows/WG, WG=128, vec4 half loads)
; ============================================================================
define amdgpu_kernel void @ds41_gemv_f16_w32(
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
  %K64    = zext i32 %K to i64
  %row64  = zext i32 %row to i64
  %w_off  = mul i64 %row64, %K64
  %w_base = getelementptr inbounds half, ptr addrspace(1) %W, i64 %w_off
  %k0     = shl i32 %lane, 2
  br label %loop

loop:
  %k   = phi i32 [ %k0, %prep ], [ %kn, %body ]
  %acc = phi float [ 0.0, %prep ], [ %a3, %body ]
  %inb = icmp ult i32 %k, %K
  br i1 %inb, label %body, label %reduce

body:
  %k64 = zext i32 %k to i64
  %pw  = getelementptr inbounds half, ptr addrspace(1) %w_base, i64 %k64
  %px  = getelementptr inbounds float, ptr addrspace(1) %x, i64 %k64
  %wv  = load <4 x half>, ptr addrspace(1) %pw, align 8
  %xv  = load <4 x float>, ptr addrspace(1) %px, align 16
  %wf  = fpext <4 x half> %wv to <4 x float>
  %w0  = extractelement <4 x float> %wf, i32 0
  %w1  = extractelement <4 x float> %wf, i32 1
  %w2  = extractelement <4 x float> %wf, i32 2
  %w3  = extractelement <4 x float> %wf, i32 3
  %x0  = extractelement <4 x float> %xv, i32 0
  %x1  = extractelement <4 x float> %xv, i32 1
  %x2  = extractelement <4 x float> %xv, i32 2
  %x3  = extractelement <4 x float> %xv, i32 3
  %a0  = call float @llvm.fma.f32(float %w0, float %x0, float %acc)
  %a1  = call float @llvm.fma.f32(float %w1, float %x1, float %a0)
  %a2  = call float @llvm.fma.f32(float %w2, float %x2, float %a1)
  %a3  = call float @llvm.fma.f32(float %w3, float %x3, float %a2)
  %kn  = add i32 %k, 128
  br label %loop

reduce:
  %sum = call float @w4_wave32_sum(float %acc)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %sc  = fmul float %sum, %scale
  %py  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %da  = icmp ne i32 %add_flag, 0
  br i1 %da, label %st_add, label %st_set

st_add:
  %old = load float, ptr addrspace(1) %py, align 4
  %nw  = fadd float %old, %sc
  store float %nw, ptr addrspace(1) %py, align 4
  br label %exit

st_set:
  store float %sc, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_gemm_f32_b5_w32 — F32 Batched B=1..5 GEMM (4 rows/WG, WG=128, vec4 loads)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_f32_b5_w32(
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
  %K64    = zext i32 %K to i64
  %M64    = zext i32 %M to i64
  %row64  = zext i32 %row to i64
  %w_off  = mul i64 %row64, %K64
  %w_base = getelementptr inbounds float, ptr addrspace(1) %W, i64 %w_off
  %k0     = shl i32 %lane, 2

  %cb0 = icmp ult i32 0, %B
  %xb0_off = mul i64 0, %K64
  %xb0_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb0_off
  %xb0 = select i1 %cb0, ptr addrspace(1) %xb0_raw, ptr addrspace(1) %x
  %cb1 = icmp ult i32 1, %B
  %xb1_off = mul i64 1, %K64
  %xb1_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb1_off
  %xb1 = select i1 %cb1, ptr addrspace(1) %xb1_raw, ptr addrspace(1) %x
  %cb2 = icmp ult i32 2, %B
  %xb2_off = mul i64 2, %K64
  %xb2_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb2_off
  %xb2 = select i1 %cb2, ptr addrspace(1) %xb2_raw, ptr addrspace(1) %x
  %cb3 = icmp ult i32 3, %B
  %xb3_off = mul i64 3, %K64
  %xb3_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb3_off
  %xb3 = select i1 %cb3, ptr addrspace(1) %xb3_raw, ptr addrspace(1) %x
  %cb4 = icmp ult i32 4, %B
  %xb4_off = mul i64 4, %K64
  %xb4_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb4_off
  %xb4 = select i1 %cb4, ptr addrspace(1) %xb4_raw, ptr addrspace(1) %x
  br label %loop

loop:
  %k = phi i32 [ %k0, %prep ], [ %kn, %body ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_3, %body ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_3, %body ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_3, %body ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_3, %body ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_3, %body ]
  %inb = icmp ult i32 %k, %K
  br i1 %inb, label %body, label %reduce

body:
  %k64 = zext i32 %k to i64
  %pw  = getelementptr inbounds float, ptr addrspace(1) %w_base, i64 %k64
  %wv  = load <4 x float>, ptr addrspace(1) %pw, align 16
  %w0 = extractelement <4 x float> %wv, i32 0
  %w1 = extractelement <4 x float> %wv, i32 1
  %w2 = extractelement <4 x float> %wv, i32 2
  %w3 = extractelement <4 x float> %wv, i32 3
  %px0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %k64
  %xv0 = load <4 x float>, ptr addrspace(1) %px0, align 16
  %x0_0 = extractelement <4 x float> %xv0, i32 0
  %x0_1 = extractelement <4 x float> %xv0, i32 1
  %x0_2 = extractelement <4 x float> %xv0, i32 2
  %x0_3 = extractelement <4 x float> %xv0, i32 3
  %a0_0 = call float @llvm.fma.f32(float %w0, float %x0_0, float %a0)
  %a0_1 = call float @llvm.fma.f32(float %w1, float %x0_1, float %a0_0)
  %a0_2 = call float @llvm.fma.f32(float %w2, float %x0_2, float %a0_1)
  %a0_3 = call float @llvm.fma.f32(float %w3, float %x0_3, float %a0_2)
  %px1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %k64
  %xv1 = load <4 x float>, ptr addrspace(1) %px1, align 16
  %x1_0 = extractelement <4 x float> %xv1, i32 0
  %x1_1 = extractelement <4 x float> %xv1, i32 1
  %x1_2 = extractelement <4 x float> %xv1, i32 2
  %x1_3 = extractelement <4 x float> %xv1, i32 3
  %a1_0 = call float @llvm.fma.f32(float %w0, float %x1_0, float %a1)
  %a1_1 = call float @llvm.fma.f32(float %w1, float %x1_1, float %a1_0)
  %a1_2 = call float @llvm.fma.f32(float %w2, float %x1_2, float %a1_1)
  %a1_3 = call float @llvm.fma.f32(float %w3, float %x1_3, float %a1_2)
  %px2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %k64
  %xv2 = load <4 x float>, ptr addrspace(1) %px2, align 16
  %x2_0 = extractelement <4 x float> %xv2, i32 0
  %x2_1 = extractelement <4 x float> %xv2, i32 1
  %x2_2 = extractelement <4 x float> %xv2, i32 2
  %x2_3 = extractelement <4 x float> %xv2, i32 3
  %a2_0 = call float @llvm.fma.f32(float %w0, float %x2_0, float %a2)
  %a2_1 = call float @llvm.fma.f32(float %w1, float %x2_1, float %a2_0)
  %a2_2 = call float @llvm.fma.f32(float %w2, float %x2_2, float %a2_1)
  %a2_3 = call float @llvm.fma.f32(float %w3, float %x2_3, float %a2_2)
  %px3 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %k64
  %xv3 = load <4 x float>, ptr addrspace(1) %px3, align 16
  %x3_0 = extractelement <4 x float> %xv3, i32 0
  %x3_1 = extractelement <4 x float> %xv3, i32 1
  %x3_2 = extractelement <4 x float> %xv3, i32 2
  %x3_3 = extractelement <4 x float> %xv3, i32 3
  %a3_0 = call float @llvm.fma.f32(float %w0, float %x3_0, float %a3)
  %a3_1 = call float @llvm.fma.f32(float %w1, float %x3_1, float %a3_0)
  %a3_2 = call float @llvm.fma.f32(float %w2, float %x3_2, float %a3_1)
  %a3_3 = call float @llvm.fma.f32(float %w3, float %x3_3, float %a3_2)
  %px4 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %k64
  %xv4 = load <4 x float>, ptr addrspace(1) %px4, align 16
  %x4_0 = extractelement <4 x float> %xv4, i32 0
  %x4_1 = extractelement <4 x float> %xv4, i32 1
  %x4_2 = extractelement <4 x float> %xv4, i32 2
  %x4_3 = extractelement <4 x float> %xv4, i32 3
  %a4_0 = call float @llvm.fma.f32(float %w0, float %x4_0, float %a4)
  %a4_1 = call float @llvm.fma.f32(float %w1, float %x4_1, float %a4_0)
  %a4_2 = call float @llvm.fma.f32(float %w2, float %x4_2, float %a4_1)
  %a4_3 = call float @llvm.fma.f32(float %w3, float %x4_3, float %a4_2)
  %kn = add i32 %k, 128
  br label %loop

reduce:
  %s0 = call float @w4_wave32_sum(float %a0)
  %s1 = call float @w4_wave32_sum(float %a1)
  %s2 = call float @w4_wave32_sum(float %a2)
  %s3 = call float @w4_wave32_sum(float %a3)
  %s4 = call float @w4_wave32_sum(float %a4)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  br i1 %cb0, label %st_b0, label %exit
st_b0:
  %sc0 = fmul float %s0, %scale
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
  br i1 %cb1, label %st_b1, label %exit
st_b1:
  %sc1 = fmul float %s1, %scale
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
  br i1 %cb2, label %st_b2, label %exit
st_b2:
  %sc2 = fmul float %s2, %scale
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
  br i1 %cb3, label %st_b3, label %exit
st_b3:
  %sc3 = fmul float %s3, %scale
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
  br i1 %cb4, label %st_b4, label %exit
st_b4:
  %sc4 = fmul float %s4, %scale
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
; ds41_gemm_f32_b16_w32 — F32 Batched B=1..16 GEMM (4 rows/WG, WG=128, vec4 loads)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_f32_b16_w32(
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
  %K64    = zext i32 %K to i64
  %M64    = zext i32 %M to i64
  %row64  = zext i32 %row to i64
  %w_off  = mul i64 %row64, %K64
  %w_base = getelementptr inbounds float, ptr addrspace(1) %W, i64 %w_off
  %k0     = shl i32 %lane, 2

  %cb0 = icmp ult i32 0, %B
  %xb0_off = mul i64 0, %K64
  %xb0_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb0_off
  %xb0 = select i1 %cb0, ptr addrspace(1) %xb0_raw, ptr addrspace(1) %x
  %cb1 = icmp ult i32 1, %B
  %xb1_off = mul i64 1, %K64
  %xb1_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb1_off
  %xb1 = select i1 %cb1, ptr addrspace(1) %xb1_raw, ptr addrspace(1) %x
  %cb2 = icmp ult i32 2, %B
  %xb2_off = mul i64 2, %K64
  %xb2_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb2_off
  %xb2 = select i1 %cb2, ptr addrspace(1) %xb2_raw, ptr addrspace(1) %x
  %cb3 = icmp ult i32 3, %B
  %xb3_off = mul i64 3, %K64
  %xb3_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb3_off
  %xb3 = select i1 %cb3, ptr addrspace(1) %xb3_raw, ptr addrspace(1) %x
  %cb4 = icmp ult i32 4, %B
  %xb4_off = mul i64 4, %K64
  %xb4_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb4_off
  %xb4 = select i1 %cb4, ptr addrspace(1) %xb4_raw, ptr addrspace(1) %x
  %cb5 = icmp ult i32 5, %B
  %xb5_off = mul i64 5, %K64
  %xb5_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb5_off
  %xb5 = select i1 %cb5, ptr addrspace(1) %xb5_raw, ptr addrspace(1) %x
  %cb6 = icmp ult i32 6, %B
  %xb6_off = mul i64 6, %K64
  %xb6_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb6_off
  %xb6 = select i1 %cb6, ptr addrspace(1) %xb6_raw, ptr addrspace(1) %x
  %cb7 = icmp ult i32 7, %B
  %xb7_off = mul i64 7, %K64
  %xb7_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb7_off
  %xb7 = select i1 %cb7, ptr addrspace(1) %xb7_raw, ptr addrspace(1) %x
  %cb8 = icmp ult i32 8, %B
  %xb8_off = mul i64 8, %K64
  %xb8_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb8_off
  %xb8 = select i1 %cb8, ptr addrspace(1) %xb8_raw, ptr addrspace(1) %x
  %cb9 = icmp ult i32 9, %B
  %xb9_off = mul i64 9, %K64
  %xb9_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb9_off
  %xb9 = select i1 %cb9, ptr addrspace(1) %xb9_raw, ptr addrspace(1) %x
  %cb10 = icmp ult i32 10, %B
  %xb10_off = mul i64 10, %K64
  %xb10_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb10_off
  %xb10 = select i1 %cb10, ptr addrspace(1) %xb10_raw, ptr addrspace(1) %x
  %cb11 = icmp ult i32 11, %B
  %xb11_off = mul i64 11, %K64
  %xb11_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb11_off
  %xb11 = select i1 %cb11, ptr addrspace(1) %xb11_raw, ptr addrspace(1) %x
  %cb12 = icmp ult i32 12, %B
  %xb12_off = mul i64 12, %K64
  %xb12_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb12_off
  %xb12 = select i1 %cb12, ptr addrspace(1) %xb12_raw, ptr addrspace(1) %x
  %cb13 = icmp ult i32 13, %B
  %xb13_off = mul i64 13, %K64
  %xb13_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb13_off
  %xb13 = select i1 %cb13, ptr addrspace(1) %xb13_raw, ptr addrspace(1) %x
  %cb14 = icmp ult i32 14, %B
  %xb14_off = mul i64 14, %K64
  %xb14_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb14_off
  %xb14 = select i1 %cb14, ptr addrspace(1) %xb14_raw, ptr addrspace(1) %x
  %cb15 = icmp ult i32 15, %B
  %xb15_off = mul i64 15, %K64
  %xb15_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb15_off
  %xb15 = select i1 %cb15, ptr addrspace(1) %xb15_raw, ptr addrspace(1) %x
  br label %loop

loop:
  %k = phi i32 [ %k0, %prep ], [ %kn, %body ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_3, %body ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_3, %body ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_3, %body ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_3, %body ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_3, %body ]
  %a5 = phi float [ 0.0, %prep ], [ %a5_3, %body ]
  %a6 = phi float [ 0.0, %prep ], [ %a6_3, %body ]
  %a7 = phi float [ 0.0, %prep ], [ %a7_3, %body ]
  %a8 = phi float [ 0.0, %prep ], [ %a8_3, %body ]
  %a9 = phi float [ 0.0, %prep ], [ %a9_3, %body ]
  %a10 = phi float [ 0.0, %prep ], [ %a10_3, %body ]
  %a11 = phi float [ 0.0, %prep ], [ %a11_3, %body ]
  %a12 = phi float [ 0.0, %prep ], [ %a12_3, %body ]
  %a13 = phi float [ 0.0, %prep ], [ %a13_3, %body ]
  %a14 = phi float [ 0.0, %prep ], [ %a14_3, %body ]
  %a15 = phi float [ 0.0, %prep ], [ %a15_3, %body ]
  %inb = icmp ult i32 %k, %K
  br i1 %inb, label %body, label %reduce

body:
  %k64 = zext i32 %k to i64
  %pw  = getelementptr inbounds float, ptr addrspace(1) %w_base, i64 %k64
  %wv  = load <4 x float>, ptr addrspace(1) %pw, align 16
  %w0 = extractelement <4 x float> %wv, i32 0
  %w1 = extractelement <4 x float> %wv, i32 1
  %w2 = extractelement <4 x float> %wv, i32 2
  %w3 = extractelement <4 x float> %wv, i32 3
  %px0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %k64
  %xv0 = load <4 x float>, ptr addrspace(1) %px0, align 16
  %x0_0 = extractelement <4 x float> %xv0, i32 0
  %x0_1 = extractelement <4 x float> %xv0, i32 1
  %x0_2 = extractelement <4 x float> %xv0, i32 2
  %x0_3 = extractelement <4 x float> %xv0, i32 3
  %a0_0 = call float @llvm.fma.f32(float %w0, float %x0_0, float %a0)
  %a0_1 = call float @llvm.fma.f32(float %w1, float %x0_1, float %a0_0)
  %a0_2 = call float @llvm.fma.f32(float %w2, float %x0_2, float %a0_1)
  %a0_3 = call float @llvm.fma.f32(float %w3, float %x0_3, float %a0_2)
  %px1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %k64
  %xv1 = load <4 x float>, ptr addrspace(1) %px1, align 16
  %x1_0 = extractelement <4 x float> %xv1, i32 0
  %x1_1 = extractelement <4 x float> %xv1, i32 1
  %x1_2 = extractelement <4 x float> %xv1, i32 2
  %x1_3 = extractelement <4 x float> %xv1, i32 3
  %a1_0 = call float @llvm.fma.f32(float %w0, float %x1_0, float %a1)
  %a1_1 = call float @llvm.fma.f32(float %w1, float %x1_1, float %a1_0)
  %a1_2 = call float @llvm.fma.f32(float %w2, float %x1_2, float %a1_1)
  %a1_3 = call float @llvm.fma.f32(float %w3, float %x1_3, float %a1_2)
  %px2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %k64
  %xv2 = load <4 x float>, ptr addrspace(1) %px2, align 16
  %x2_0 = extractelement <4 x float> %xv2, i32 0
  %x2_1 = extractelement <4 x float> %xv2, i32 1
  %x2_2 = extractelement <4 x float> %xv2, i32 2
  %x2_3 = extractelement <4 x float> %xv2, i32 3
  %a2_0 = call float @llvm.fma.f32(float %w0, float %x2_0, float %a2)
  %a2_1 = call float @llvm.fma.f32(float %w1, float %x2_1, float %a2_0)
  %a2_2 = call float @llvm.fma.f32(float %w2, float %x2_2, float %a2_1)
  %a2_3 = call float @llvm.fma.f32(float %w3, float %x2_3, float %a2_2)
  %px3 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %k64
  %xv3 = load <4 x float>, ptr addrspace(1) %px3, align 16
  %x3_0 = extractelement <4 x float> %xv3, i32 0
  %x3_1 = extractelement <4 x float> %xv3, i32 1
  %x3_2 = extractelement <4 x float> %xv3, i32 2
  %x3_3 = extractelement <4 x float> %xv3, i32 3
  %a3_0 = call float @llvm.fma.f32(float %w0, float %x3_0, float %a3)
  %a3_1 = call float @llvm.fma.f32(float %w1, float %x3_1, float %a3_0)
  %a3_2 = call float @llvm.fma.f32(float %w2, float %x3_2, float %a3_1)
  %a3_3 = call float @llvm.fma.f32(float %w3, float %x3_3, float %a3_2)
  %px4 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %k64
  %xv4 = load <4 x float>, ptr addrspace(1) %px4, align 16
  %x4_0 = extractelement <4 x float> %xv4, i32 0
  %x4_1 = extractelement <4 x float> %xv4, i32 1
  %x4_2 = extractelement <4 x float> %xv4, i32 2
  %x4_3 = extractelement <4 x float> %xv4, i32 3
  %a4_0 = call float @llvm.fma.f32(float %w0, float %x4_0, float %a4)
  %a4_1 = call float @llvm.fma.f32(float %w1, float %x4_1, float %a4_0)
  %a4_2 = call float @llvm.fma.f32(float %w2, float %x4_2, float %a4_1)
  %a4_3 = call float @llvm.fma.f32(float %w3, float %x4_3, float %a4_2)
  %px5 = getelementptr inbounds float, ptr addrspace(1) %xb5, i64 %k64
  %xv5 = load <4 x float>, ptr addrspace(1) %px5, align 16
  %x5_0 = extractelement <4 x float> %xv5, i32 0
  %x5_1 = extractelement <4 x float> %xv5, i32 1
  %x5_2 = extractelement <4 x float> %xv5, i32 2
  %x5_3 = extractelement <4 x float> %xv5, i32 3
  %a5_0 = call float @llvm.fma.f32(float %w0, float %x5_0, float %a5)
  %a5_1 = call float @llvm.fma.f32(float %w1, float %x5_1, float %a5_0)
  %a5_2 = call float @llvm.fma.f32(float %w2, float %x5_2, float %a5_1)
  %a5_3 = call float @llvm.fma.f32(float %w3, float %x5_3, float %a5_2)
  %px6 = getelementptr inbounds float, ptr addrspace(1) %xb6, i64 %k64
  %xv6 = load <4 x float>, ptr addrspace(1) %px6, align 16
  %x6_0 = extractelement <4 x float> %xv6, i32 0
  %x6_1 = extractelement <4 x float> %xv6, i32 1
  %x6_2 = extractelement <4 x float> %xv6, i32 2
  %x6_3 = extractelement <4 x float> %xv6, i32 3
  %a6_0 = call float @llvm.fma.f32(float %w0, float %x6_0, float %a6)
  %a6_1 = call float @llvm.fma.f32(float %w1, float %x6_1, float %a6_0)
  %a6_2 = call float @llvm.fma.f32(float %w2, float %x6_2, float %a6_1)
  %a6_3 = call float @llvm.fma.f32(float %w3, float %x6_3, float %a6_2)
  %px7 = getelementptr inbounds float, ptr addrspace(1) %xb7, i64 %k64
  %xv7 = load <4 x float>, ptr addrspace(1) %px7, align 16
  %x7_0 = extractelement <4 x float> %xv7, i32 0
  %x7_1 = extractelement <4 x float> %xv7, i32 1
  %x7_2 = extractelement <4 x float> %xv7, i32 2
  %x7_3 = extractelement <4 x float> %xv7, i32 3
  %a7_0 = call float @llvm.fma.f32(float %w0, float %x7_0, float %a7)
  %a7_1 = call float @llvm.fma.f32(float %w1, float %x7_1, float %a7_0)
  %a7_2 = call float @llvm.fma.f32(float %w2, float %x7_2, float %a7_1)
  %a7_3 = call float @llvm.fma.f32(float %w3, float %x7_3, float %a7_2)
  %px8 = getelementptr inbounds float, ptr addrspace(1) %xb8, i64 %k64
  %xv8 = load <4 x float>, ptr addrspace(1) %px8, align 16
  %x8_0 = extractelement <4 x float> %xv8, i32 0
  %x8_1 = extractelement <4 x float> %xv8, i32 1
  %x8_2 = extractelement <4 x float> %xv8, i32 2
  %x8_3 = extractelement <4 x float> %xv8, i32 3
  %a8_0 = call float @llvm.fma.f32(float %w0, float %x8_0, float %a8)
  %a8_1 = call float @llvm.fma.f32(float %w1, float %x8_1, float %a8_0)
  %a8_2 = call float @llvm.fma.f32(float %w2, float %x8_2, float %a8_1)
  %a8_3 = call float @llvm.fma.f32(float %w3, float %x8_3, float %a8_2)
  %px9 = getelementptr inbounds float, ptr addrspace(1) %xb9, i64 %k64
  %xv9 = load <4 x float>, ptr addrspace(1) %px9, align 16
  %x9_0 = extractelement <4 x float> %xv9, i32 0
  %x9_1 = extractelement <4 x float> %xv9, i32 1
  %x9_2 = extractelement <4 x float> %xv9, i32 2
  %x9_3 = extractelement <4 x float> %xv9, i32 3
  %a9_0 = call float @llvm.fma.f32(float %w0, float %x9_0, float %a9)
  %a9_1 = call float @llvm.fma.f32(float %w1, float %x9_1, float %a9_0)
  %a9_2 = call float @llvm.fma.f32(float %w2, float %x9_2, float %a9_1)
  %a9_3 = call float @llvm.fma.f32(float %w3, float %x9_3, float %a9_2)
  %px10 = getelementptr inbounds float, ptr addrspace(1) %xb10, i64 %k64
  %xv10 = load <4 x float>, ptr addrspace(1) %px10, align 16
  %x10_0 = extractelement <4 x float> %xv10, i32 0
  %x10_1 = extractelement <4 x float> %xv10, i32 1
  %x10_2 = extractelement <4 x float> %xv10, i32 2
  %x10_3 = extractelement <4 x float> %xv10, i32 3
  %a10_0 = call float @llvm.fma.f32(float %w0, float %x10_0, float %a10)
  %a10_1 = call float @llvm.fma.f32(float %w1, float %x10_1, float %a10_0)
  %a10_2 = call float @llvm.fma.f32(float %w2, float %x10_2, float %a10_1)
  %a10_3 = call float @llvm.fma.f32(float %w3, float %x10_3, float %a10_2)
  %px11 = getelementptr inbounds float, ptr addrspace(1) %xb11, i64 %k64
  %xv11 = load <4 x float>, ptr addrspace(1) %px11, align 16
  %x11_0 = extractelement <4 x float> %xv11, i32 0
  %x11_1 = extractelement <4 x float> %xv11, i32 1
  %x11_2 = extractelement <4 x float> %xv11, i32 2
  %x11_3 = extractelement <4 x float> %xv11, i32 3
  %a11_0 = call float @llvm.fma.f32(float %w0, float %x11_0, float %a11)
  %a11_1 = call float @llvm.fma.f32(float %w1, float %x11_1, float %a11_0)
  %a11_2 = call float @llvm.fma.f32(float %w2, float %x11_2, float %a11_1)
  %a11_3 = call float @llvm.fma.f32(float %w3, float %x11_3, float %a11_2)
  %px12 = getelementptr inbounds float, ptr addrspace(1) %xb12, i64 %k64
  %xv12 = load <4 x float>, ptr addrspace(1) %px12, align 16
  %x12_0 = extractelement <4 x float> %xv12, i32 0
  %x12_1 = extractelement <4 x float> %xv12, i32 1
  %x12_2 = extractelement <4 x float> %xv12, i32 2
  %x12_3 = extractelement <4 x float> %xv12, i32 3
  %a12_0 = call float @llvm.fma.f32(float %w0, float %x12_0, float %a12)
  %a12_1 = call float @llvm.fma.f32(float %w1, float %x12_1, float %a12_0)
  %a12_2 = call float @llvm.fma.f32(float %w2, float %x12_2, float %a12_1)
  %a12_3 = call float @llvm.fma.f32(float %w3, float %x12_3, float %a12_2)
  %px13 = getelementptr inbounds float, ptr addrspace(1) %xb13, i64 %k64
  %xv13 = load <4 x float>, ptr addrspace(1) %px13, align 16
  %x13_0 = extractelement <4 x float> %xv13, i32 0
  %x13_1 = extractelement <4 x float> %xv13, i32 1
  %x13_2 = extractelement <4 x float> %xv13, i32 2
  %x13_3 = extractelement <4 x float> %xv13, i32 3
  %a13_0 = call float @llvm.fma.f32(float %w0, float %x13_0, float %a13)
  %a13_1 = call float @llvm.fma.f32(float %w1, float %x13_1, float %a13_0)
  %a13_2 = call float @llvm.fma.f32(float %w2, float %x13_2, float %a13_1)
  %a13_3 = call float @llvm.fma.f32(float %w3, float %x13_3, float %a13_2)
  %px14 = getelementptr inbounds float, ptr addrspace(1) %xb14, i64 %k64
  %xv14 = load <4 x float>, ptr addrspace(1) %px14, align 16
  %x14_0 = extractelement <4 x float> %xv14, i32 0
  %x14_1 = extractelement <4 x float> %xv14, i32 1
  %x14_2 = extractelement <4 x float> %xv14, i32 2
  %x14_3 = extractelement <4 x float> %xv14, i32 3
  %a14_0 = call float @llvm.fma.f32(float %w0, float %x14_0, float %a14)
  %a14_1 = call float @llvm.fma.f32(float %w1, float %x14_1, float %a14_0)
  %a14_2 = call float @llvm.fma.f32(float %w2, float %x14_2, float %a14_1)
  %a14_3 = call float @llvm.fma.f32(float %w3, float %x14_3, float %a14_2)
  %px15 = getelementptr inbounds float, ptr addrspace(1) %xb15, i64 %k64
  %xv15 = load <4 x float>, ptr addrspace(1) %px15, align 16
  %x15_0 = extractelement <4 x float> %xv15, i32 0
  %x15_1 = extractelement <4 x float> %xv15, i32 1
  %x15_2 = extractelement <4 x float> %xv15, i32 2
  %x15_3 = extractelement <4 x float> %xv15, i32 3
  %a15_0 = call float @llvm.fma.f32(float %w0, float %x15_0, float %a15)
  %a15_1 = call float @llvm.fma.f32(float %w1, float %x15_1, float %a15_0)
  %a15_2 = call float @llvm.fma.f32(float %w2, float %x15_2, float %a15_1)
  %a15_3 = call float @llvm.fma.f32(float %w3, float %x15_3, float %a15_2)
  %kn = add i32 %k, 128
  br label %loop

reduce:
  %s0 = call float @w4_wave32_sum(float %a0)
  %s1 = call float @w4_wave32_sum(float %a1)
  %s2 = call float @w4_wave32_sum(float %a2)
  %s3 = call float @w4_wave32_sum(float %a3)
  %s4 = call float @w4_wave32_sum(float %a4)
  %s5 = call float @w4_wave32_sum(float %a5)
  %s6 = call float @w4_wave32_sum(float %a6)
  %s7 = call float @w4_wave32_sum(float %a7)
  %s8 = call float @w4_wave32_sum(float %a8)
  %s9 = call float @w4_wave32_sum(float %a9)
  %s10 = call float @w4_wave32_sum(float %a10)
  %s11 = call float @w4_wave32_sum(float %a11)
  %s12 = call float @w4_wave32_sum(float %a12)
  %s13 = call float @w4_wave32_sum(float %a13)
  %s14 = call float @w4_wave32_sum(float %a14)
  %s15 = call float @w4_wave32_sum(float %a15)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  br i1 %cb0, label %st_b0, label %exit
st_b0:
  %sc0 = fmul float %s0, %scale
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
  br i1 %cb1, label %st_b1, label %exit
st_b1:
  %sc1 = fmul float %s1, %scale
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
  br i1 %cb2, label %st_b2, label %exit
st_b2:
  %sc2 = fmul float %s2, %scale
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
  br i1 %cb3, label %st_b3, label %exit
st_b3:
  %sc3 = fmul float %s3, %scale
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
  br i1 %cb4, label %st_b4, label %exit
st_b4:
  %sc4 = fmul float %s4, %scale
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
  br i1 %cb5, label %st_b5, label %exit
st_b5:
  %sc5 = fmul float %s5, %scale
  %yb5_off = mul i64 5, %M64
  %y5_idx = add i64 %yb5_off, %row64
  %py5 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y5_idx
  br i1 %da, label %sta5, label %sts5
sta5:
  %old5 = load float, ptr addrspace(1) %py5, align 4
  %nw5 = fadd float %old5, %sc5
  store float %nw5, ptr addrspace(1) %py5, align 4
  br label %stn5
sts5:
  store float %sc5, ptr addrspace(1) %py5, align 4
  br label %stn5
stn5:
  br i1 %cb6, label %st_b6, label %exit
st_b6:
  %sc6 = fmul float %s6, %scale
  %yb6_off = mul i64 6, %M64
  %y6_idx = add i64 %yb6_off, %row64
  %py6 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y6_idx
  br i1 %da, label %sta6, label %sts6
sta6:
  %old6 = load float, ptr addrspace(1) %py6, align 4
  %nw6 = fadd float %old6, %sc6
  store float %nw6, ptr addrspace(1) %py6, align 4
  br label %stn6
sts6:
  store float %sc6, ptr addrspace(1) %py6, align 4
  br label %stn6
stn6:
  br i1 %cb7, label %st_b7, label %exit
st_b7:
  %sc7 = fmul float %s7, %scale
  %yb7_off = mul i64 7, %M64
  %y7_idx = add i64 %yb7_off, %row64
  %py7 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y7_idx
  br i1 %da, label %sta7, label %sts7
sta7:
  %old7 = load float, ptr addrspace(1) %py7, align 4
  %nw7 = fadd float %old7, %sc7
  store float %nw7, ptr addrspace(1) %py7, align 4
  br label %stn7
sts7:
  store float %sc7, ptr addrspace(1) %py7, align 4
  br label %stn7
stn7:
  br i1 %cb8, label %st_b8, label %exit
st_b8:
  %sc8 = fmul float %s8, %scale
  %yb8_off = mul i64 8, %M64
  %y8_idx = add i64 %yb8_off, %row64
  %py8 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y8_idx
  br i1 %da, label %sta8, label %sts8
sta8:
  %old8 = load float, ptr addrspace(1) %py8, align 4
  %nw8 = fadd float %old8, %sc8
  store float %nw8, ptr addrspace(1) %py8, align 4
  br label %stn8
sts8:
  store float %sc8, ptr addrspace(1) %py8, align 4
  br label %stn8
stn8:
  br i1 %cb9, label %st_b9, label %exit
st_b9:
  %sc9 = fmul float %s9, %scale
  %yb9_off = mul i64 9, %M64
  %y9_idx = add i64 %yb9_off, %row64
  %py9 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y9_idx
  br i1 %da, label %sta9, label %sts9
sta9:
  %old9 = load float, ptr addrspace(1) %py9, align 4
  %nw9 = fadd float %old9, %sc9
  store float %nw9, ptr addrspace(1) %py9, align 4
  br label %stn9
sts9:
  store float %sc9, ptr addrspace(1) %py9, align 4
  br label %stn9
stn9:
  br i1 %cb10, label %st_b10, label %exit
st_b10:
  %sc10 = fmul float %s10, %scale
  %yb10_off = mul i64 10, %M64
  %y10_idx = add i64 %yb10_off, %row64
  %py10 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y10_idx
  br i1 %da, label %sta10, label %sts10
sta10:
  %old10 = load float, ptr addrspace(1) %py10, align 4
  %nw10 = fadd float %old10, %sc10
  store float %nw10, ptr addrspace(1) %py10, align 4
  br label %stn10
sts10:
  store float %sc10, ptr addrspace(1) %py10, align 4
  br label %stn10
stn10:
  br i1 %cb11, label %st_b11, label %exit
st_b11:
  %sc11 = fmul float %s11, %scale
  %yb11_off = mul i64 11, %M64
  %y11_idx = add i64 %yb11_off, %row64
  %py11 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y11_idx
  br i1 %da, label %sta11, label %sts11
sta11:
  %old11 = load float, ptr addrspace(1) %py11, align 4
  %nw11 = fadd float %old11, %sc11
  store float %nw11, ptr addrspace(1) %py11, align 4
  br label %stn11
sts11:
  store float %sc11, ptr addrspace(1) %py11, align 4
  br label %stn11
stn11:
  br i1 %cb12, label %st_b12, label %exit
st_b12:
  %sc12 = fmul float %s12, %scale
  %yb12_off = mul i64 12, %M64
  %y12_idx = add i64 %yb12_off, %row64
  %py12 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y12_idx
  br i1 %da, label %sta12, label %sts12
sta12:
  %old12 = load float, ptr addrspace(1) %py12, align 4
  %nw12 = fadd float %old12, %sc12
  store float %nw12, ptr addrspace(1) %py12, align 4
  br label %stn12
sts12:
  store float %sc12, ptr addrspace(1) %py12, align 4
  br label %stn12
stn12:
  br i1 %cb13, label %st_b13, label %exit
st_b13:
  %sc13 = fmul float %s13, %scale
  %yb13_off = mul i64 13, %M64
  %y13_idx = add i64 %yb13_off, %row64
  %py13 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y13_idx
  br i1 %da, label %sta13, label %sts13
sta13:
  %old13 = load float, ptr addrspace(1) %py13, align 4
  %nw13 = fadd float %old13, %sc13
  store float %nw13, ptr addrspace(1) %py13, align 4
  br label %stn13
sts13:
  store float %sc13, ptr addrspace(1) %py13, align 4
  br label %stn13
stn13:
  br i1 %cb14, label %st_b14, label %exit
st_b14:
  %sc14 = fmul float %s14, %scale
  %yb14_off = mul i64 14, %M64
  %y14_idx = add i64 %yb14_off, %row64
  %py14 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y14_idx
  br i1 %da, label %sta14, label %sts14
sta14:
  %old14 = load float, ptr addrspace(1) %py14, align 4
  %nw14 = fadd float %old14, %sc14
  store float %nw14, ptr addrspace(1) %py14, align 4
  br label %stn14
sts14:
  store float %sc14, ptr addrspace(1) %py14, align 4
  br label %stn14
stn14:
  br i1 %cb15, label %st_b15, label %exit
st_b15:
  %sc15 = fmul float %s15, %scale
  %yb15_off = mul i64 15, %M64
  %y15_idx = add i64 %yb15_off, %row64
  %py15 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y15_idx
  br i1 %da, label %sta15, label %sts15
sta15:
  %old15 = load float, ptr addrspace(1) %py15, align 4
  %nw15 = fadd float %old15, %sc15
  store float %nw15, ptr addrspace(1) %py15, align 4
  br label %stn15
sts15:
  store float %sc15, ptr addrspace(1) %py15, align 4
  br label %stn15
stn15:
  br label %exit

exit:
  ret void
}

; ============================================================================
; 4. ds41_gemm_q8_0_b16_w32 — Q8_0 Batched B=1..16 GEMM (4 rows/WG, WG=128)
;    block_q8_0: 34 B / 32 elems (f16 d@0, int8 qs[32]@2), 1 lane = 1 elem!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q8_0_b16_w32(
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
  %nb     = lshr i32 %K, 5
  %nb64   = zext i32 %nb to i64
  %K64    = zext i32 %K to i64
  %M64    = zext i32 %M to i64
  %row64  = zext i32 %row to i64
  %row_b  = mul i64 %nb64, 34
  %w_off  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %lane2  = add i32 %lane, 2
  %l2_64  = zext i32 %lane2 to i64

  %cb0 = icmp ult i32 0, %B
  %xb0_off = mul i64 0, %K64
  %xb0_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb0_off
  %xb0 = select i1 %cb0, ptr addrspace(1) %xb0_raw, ptr addrspace(1) %x
  %cb1 = icmp ult i32 1, %B
  %xb1_off = mul i64 1, %K64
  %xb1_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb1_off
  %xb1 = select i1 %cb1, ptr addrspace(1) %xb1_raw, ptr addrspace(1) %x
  %cb2 = icmp ult i32 2, %B
  %xb2_off = mul i64 2, %K64
  %xb2_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb2_off
  %xb2 = select i1 %cb2, ptr addrspace(1) %xb2_raw, ptr addrspace(1) %x
  %cb3 = icmp ult i32 3, %B
  %xb3_off = mul i64 3, %K64
  %xb3_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb3_off
  %xb3 = select i1 %cb3, ptr addrspace(1) %xb3_raw, ptr addrspace(1) %x
  %cb4 = icmp ult i32 4, %B
  %xb4_off = mul i64 4, %K64
  %xb4_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb4_off
  %xb4 = select i1 %cb4, ptr addrspace(1) %xb4_raw, ptr addrspace(1) %x
  %cb5 = icmp ult i32 5, %B
  %xb5_off = mul i64 5, %K64
  %xb5_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb5_off
  %xb5 = select i1 %cb5, ptr addrspace(1) %xb5_raw, ptr addrspace(1) %x
  %cb6 = icmp ult i32 6, %B
  %xb6_off = mul i64 6, %K64
  %xb6_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb6_off
  %xb6 = select i1 %cb6, ptr addrspace(1) %xb6_raw, ptr addrspace(1) %x
  %cb7 = icmp ult i32 7, %B
  %xb7_off = mul i64 7, %K64
  %xb7_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb7_off
  %xb7 = select i1 %cb7, ptr addrspace(1) %xb7_raw, ptr addrspace(1) %x
  %cb8 = icmp ult i32 8, %B
  %xb8_off = mul i64 8, %K64
  %xb8_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb8_off
  %xb8 = select i1 %cb8, ptr addrspace(1) %xb8_raw, ptr addrspace(1) %x
  %cb9 = icmp ult i32 9, %B
  %xb9_off = mul i64 9, %K64
  %xb9_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb9_off
  %xb9 = select i1 %cb9, ptr addrspace(1) %xb9_raw, ptr addrspace(1) %x
  %cb10 = icmp ult i32 10, %B
  %xb10_off = mul i64 10, %K64
  %xb10_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb10_off
  %xb10 = select i1 %cb10, ptr addrspace(1) %xb10_raw, ptr addrspace(1) %x
  %cb11 = icmp ult i32 11, %B
  %xb11_off = mul i64 11, %K64
  %xb11_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb11_off
  %xb11 = select i1 %cb11, ptr addrspace(1) %xb11_raw, ptr addrspace(1) %x
  %cb12 = icmp ult i32 12, %B
  %xb12_off = mul i64 12, %K64
  %xb12_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb12_off
  %xb12 = select i1 %cb12, ptr addrspace(1) %xb12_raw, ptr addrspace(1) %x
  %cb13 = icmp ult i32 13, %B
  %xb13_off = mul i64 13, %K64
  %xb13_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb13_off
  %xb13 = select i1 %cb13, ptr addrspace(1) %xb13_raw, ptr addrspace(1) %x
  %cb14 = icmp ult i32 14, %B
  %xb14_off = mul i64 14, %K64
  %xb14_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb14_off
  %xb14 = select i1 %cb14, ptr addrspace(1) %xb14_raw, ptr addrspace(1) %x
  %cb15 = icmp ult i32 15, %B
  %xb15_off = mul i64 15, %K64
  %xb15_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb15_off
  %xb15 = select i1 %cb15, ptr addrspace(1) %xb15_raw, ptr addrspace(1) %x
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_n, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_n, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_n, %loop ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_n, %loop ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_n, %loop ]
  %a5 = phi float [ 0.0, %prep ], [ %a5_n, %loop ]
  %a6 = phi float [ 0.0, %prep ], [ %a6_n, %loop ]
  %a7 = phi float [ 0.0, %prep ], [ %a7_n, %loop ]
  %a8 = phi float [ 0.0, %prep ], [ %a8_n, %loop ]
  %a9 = phi float [ 0.0, %prep ], [ %a9_n, %loop ]
  %a10 = phi float [ 0.0, %prep ], [ %a10_n, %loop ]
  %a11 = phi float [ 0.0, %prep ], [ %a11_n, %loop ]
  %a12 = phi float [ 0.0, %prep ], [ %a12_n, %loop ]
  %a13 = phi float [ 0.0, %prep ], [ %a13_n, %loop ]
  %a14 = phi float [ 0.0, %prep ], [ %a14_n, %loop ]
  %a15 = phi float [ 0.0, %prep ], [ %a15_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 34
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %d    = call float @w4_load_f16(ptr addrspace(1) %blk)
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %l2_64
  %qb   = load i8, ptr addrspace(1) %pq, align 1
  %qf   = sitofp i8 %qb to float
  %w    = fmul float %d, %qf
  %kb   = shl i32 %bi, 5
  %ki   = add i32 %kb, %lane
  %ki64 = zext i32 %ki to i64
  %px0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %ki64
  %xv0 = load float, ptr addrspace(1) %px0, align 4
  %a0_n = call float @llvm.fma.f32(float %w, float %xv0, float %a0)
  %px1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %ki64
  %xv1 = load float, ptr addrspace(1) %px1, align 4
  %a1_n = call float @llvm.fma.f32(float %w, float %xv1, float %a1)
  %px2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %ki64
  %xv2 = load float, ptr addrspace(1) %px2, align 4
  %a2_n = call float @llvm.fma.f32(float %w, float %xv2, float %a2)
  %px3 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %ki64
  %xv3 = load float, ptr addrspace(1) %px3, align 4
  %a3_n = call float @llvm.fma.f32(float %w, float %xv3, float %a3)
  %px4 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %ki64
  %xv4 = load float, ptr addrspace(1) %px4, align 4
  %a4_n = call float @llvm.fma.f32(float %w, float %xv4, float %a4)
  %px5 = getelementptr inbounds float, ptr addrspace(1) %xb5, i64 %ki64
  %xv5 = load float, ptr addrspace(1) %px5, align 4
  %a5_n = call float @llvm.fma.f32(float %w, float %xv5, float %a5)
  %px6 = getelementptr inbounds float, ptr addrspace(1) %xb6, i64 %ki64
  %xv6 = load float, ptr addrspace(1) %px6, align 4
  %a6_n = call float @llvm.fma.f32(float %w, float %xv6, float %a6)
  %px7 = getelementptr inbounds float, ptr addrspace(1) %xb7, i64 %ki64
  %xv7 = load float, ptr addrspace(1) %px7, align 4
  %a7_n = call float @llvm.fma.f32(float %w, float %xv7, float %a7)
  %px8 = getelementptr inbounds float, ptr addrspace(1) %xb8, i64 %ki64
  %xv8 = load float, ptr addrspace(1) %px8, align 4
  %a8_n = call float @llvm.fma.f32(float %w, float %xv8, float %a8)
  %px9 = getelementptr inbounds float, ptr addrspace(1) %xb9, i64 %ki64
  %xv9 = load float, ptr addrspace(1) %px9, align 4
  %a9_n = call float @llvm.fma.f32(float %w, float %xv9, float %a9)
  %px10 = getelementptr inbounds float, ptr addrspace(1) %xb10, i64 %ki64
  %xv10 = load float, ptr addrspace(1) %px10, align 4
  %a10_n = call float @llvm.fma.f32(float %w, float %xv10, float %a10)
  %px11 = getelementptr inbounds float, ptr addrspace(1) %xb11, i64 %ki64
  %xv11 = load float, ptr addrspace(1) %px11, align 4
  %a11_n = call float @llvm.fma.f32(float %w, float %xv11, float %a11)
  %px12 = getelementptr inbounds float, ptr addrspace(1) %xb12, i64 %ki64
  %xv12 = load float, ptr addrspace(1) %px12, align 4
  %a12_n = call float @llvm.fma.f32(float %w, float %xv12, float %a12)
  %px13 = getelementptr inbounds float, ptr addrspace(1) %xb13, i64 %ki64
  %xv13 = load float, ptr addrspace(1) %px13, align 4
  %a13_n = call float @llvm.fma.f32(float %w, float %xv13, float %a13)
  %px14 = getelementptr inbounds float, ptr addrspace(1) %xb14, i64 %ki64
  %xv14 = load float, ptr addrspace(1) %px14, align 4
  %a14_n = call float @llvm.fma.f32(float %w, float %xv14, float %a14)
  %px15 = getelementptr inbounds float, ptr addrspace(1) %xb15, i64 %ki64
  %xv15 = load float, ptr addrspace(1) %px15, align 4
  %a15_n = call float @llvm.fma.f32(float %w, float %xv15, float %a15)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %s0 = call float @w4_wave32_sum(float %a0_n)
  %s1 = call float @w4_wave32_sum(float %a1_n)
  %s2 = call float @w4_wave32_sum(float %a2_n)
  %s3 = call float @w4_wave32_sum(float %a3_n)
  %s4 = call float @w4_wave32_sum(float %a4_n)
  %s5 = call float @w4_wave32_sum(float %a5_n)
  %s6 = call float @w4_wave32_sum(float %a6_n)
  %s7 = call float @w4_wave32_sum(float %a7_n)
  %s8 = call float @w4_wave32_sum(float %a8_n)
  %s9 = call float @w4_wave32_sum(float %a9_n)
  %s10 = call float @w4_wave32_sum(float %a10_n)
  %s11 = call float @w4_wave32_sum(float %a11_n)
  %s12 = call float @w4_wave32_sum(float %a12_n)
  %s13 = call float @w4_wave32_sum(float %a13_n)
  %s14 = call float @w4_wave32_sum(float %a14_n)
  %s15 = call float @w4_wave32_sum(float %a15_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  br i1 %cb0, label %st_b0, label %exit
st_b0:
  %sc0 = fmul float %s0, %scale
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
  br i1 %cb1, label %st_b1, label %exit
st_b1:
  %sc1 = fmul float %s1, %scale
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
  br i1 %cb2, label %st_b2, label %exit
st_b2:
  %sc2 = fmul float %s2, %scale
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
  br i1 %cb3, label %st_b3, label %exit
st_b3:
  %sc3 = fmul float %s3, %scale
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
  br i1 %cb4, label %st_b4, label %exit
st_b4:
  %sc4 = fmul float %s4, %scale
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
  br i1 %cb5, label %st_b5, label %exit
st_b5:
  %sc5 = fmul float %s5, %scale
  %yb5_off = mul i64 5, %M64
  %y5_idx = add i64 %yb5_off, %row64
  %py5 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y5_idx
  br i1 %da, label %sta5, label %sts5
sta5:
  %old5 = load float, ptr addrspace(1) %py5, align 4
  %nw5 = fadd float %old5, %sc5
  store float %nw5, ptr addrspace(1) %py5, align 4
  br label %stn5
sts5:
  store float %sc5, ptr addrspace(1) %py5, align 4
  br label %stn5
stn5:
  br i1 %cb6, label %st_b6, label %exit
st_b6:
  %sc6 = fmul float %s6, %scale
  %yb6_off = mul i64 6, %M64
  %y6_idx = add i64 %yb6_off, %row64
  %py6 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y6_idx
  br i1 %da, label %sta6, label %sts6
sta6:
  %old6 = load float, ptr addrspace(1) %py6, align 4
  %nw6 = fadd float %old6, %sc6
  store float %nw6, ptr addrspace(1) %py6, align 4
  br label %stn6
sts6:
  store float %sc6, ptr addrspace(1) %py6, align 4
  br label %stn6
stn6:
  br i1 %cb7, label %st_b7, label %exit
st_b7:
  %sc7 = fmul float %s7, %scale
  %yb7_off = mul i64 7, %M64
  %y7_idx = add i64 %yb7_off, %row64
  %py7 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y7_idx
  br i1 %da, label %sta7, label %sts7
sta7:
  %old7 = load float, ptr addrspace(1) %py7, align 4
  %nw7 = fadd float %old7, %sc7
  store float %nw7, ptr addrspace(1) %py7, align 4
  br label %stn7
sts7:
  store float %sc7, ptr addrspace(1) %py7, align 4
  br label %stn7
stn7:
  br i1 %cb8, label %st_b8, label %exit
st_b8:
  %sc8 = fmul float %s8, %scale
  %yb8_off = mul i64 8, %M64
  %y8_idx = add i64 %yb8_off, %row64
  %py8 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y8_idx
  br i1 %da, label %sta8, label %sts8
sta8:
  %old8 = load float, ptr addrspace(1) %py8, align 4
  %nw8 = fadd float %old8, %sc8
  store float %nw8, ptr addrspace(1) %py8, align 4
  br label %stn8
sts8:
  store float %sc8, ptr addrspace(1) %py8, align 4
  br label %stn8
stn8:
  br i1 %cb9, label %st_b9, label %exit
st_b9:
  %sc9 = fmul float %s9, %scale
  %yb9_off = mul i64 9, %M64
  %y9_idx = add i64 %yb9_off, %row64
  %py9 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y9_idx
  br i1 %da, label %sta9, label %sts9
sta9:
  %old9 = load float, ptr addrspace(1) %py9, align 4
  %nw9 = fadd float %old9, %sc9
  store float %nw9, ptr addrspace(1) %py9, align 4
  br label %stn9
sts9:
  store float %sc9, ptr addrspace(1) %py9, align 4
  br label %stn9
stn9:
  br i1 %cb10, label %st_b10, label %exit
st_b10:
  %sc10 = fmul float %s10, %scale
  %yb10_off = mul i64 10, %M64
  %y10_idx = add i64 %yb10_off, %row64
  %py10 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y10_idx
  br i1 %da, label %sta10, label %sts10
sta10:
  %old10 = load float, ptr addrspace(1) %py10, align 4
  %nw10 = fadd float %old10, %sc10
  store float %nw10, ptr addrspace(1) %py10, align 4
  br label %stn10
sts10:
  store float %sc10, ptr addrspace(1) %py10, align 4
  br label %stn10
stn10:
  br i1 %cb11, label %st_b11, label %exit
st_b11:
  %sc11 = fmul float %s11, %scale
  %yb11_off = mul i64 11, %M64
  %y11_idx = add i64 %yb11_off, %row64
  %py11 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y11_idx
  br i1 %da, label %sta11, label %sts11
sta11:
  %old11 = load float, ptr addrspace(1) %py11, align 4
  %nw11 = fadd float %old11, %sc11
  store float %nw11, ptr addrspace(1) %py11, align 4
  br label %stn11
sts11:
  store float %sc11, ptr addrspace(1) %py11, align 4
  br label %stn11
stn11:
  br i1 %cb12, label %st_b12, label %exit
st_b12:
  %sc12 = fmul float %s12, %scale
  %yb12_off = mul i64 12, %M64
  %y12_idx = add i64 %yb12_off, %row64
  %py12 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y12_idx
  br i1 %da, label %sta12, label %sts12
sta12:
  %old12 = load float, ptr addrspace(1) %py12, align 4
  %nw12 = fadd float %old12, %sc12
  store float %nw12, ptr addrspace(1) %py12, align 4
  br label %stn12
sts12:
  store float %sc12, ptr addrspace(1) %py12, align 4
  br label %stn12
stn12:
  br i1 %cb13, label %st_b13, label %exit
st_b13:
  %sc13 = fmul float %s13, %scale
  %yb13_off = mul i64 13, %M64
  %y13_idx = add i64 %yb13_off, %row64
  %py13 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y13_idx
  br i1 %da, label %sta13, label %sts13
sta13:
  %old13 = load float, ptr addrspace(1) %py13, align 4
  %nw13 = fadd float %old13, %sc13
  store float %nw13, ptr addrspace(1) %py13, align 4
  br label %stn13
sts13:
  store float %sc13, ptr addrspace(1) %py13, align 4
  br label %stn13
stn13:
  br i1 %cb14, label %st_b14, label %exit
st_b14:
  %sc14 = fmul float %s14, %scale
  %yb14_off = mul i64 14, %M64
  %y14_idx = add i64 %yb14_off, %row64
  %py14 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y14_idx
  br i1 %da, label %sta14, label %sts14
sta14:
  %old14 = load float, ptr addrspace(1) %py14, align 4
  %nw14 = fadd float %old14, %sc14
  store float %nw14, ptr addrspace(1) %py14, align 4
  br label %stn14
sts14:
  store float %sc14, ptr addrspace(1) %py14, align 4
  br label %stn14
stn14:
  br i1 %cb15, label %st_b15, label %exit
st_b15:
  %sc15 = fmul float %s15, %scale
  %yb15_off = mul i64 15, %M64
  %y15_idx = add i64 %yb15_off, %row64
  %py15 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y15_idx
  br i1 %da, label %sta15, label %sts15
sta15:
  %old15 = load float, ptr addrspace(1) %py15, align 4
  %nw15 = fadd float %old15, %sc15
  store float %nw15, ptr addrspace(1) %py15, align 4
  br label %stn15
sts15:
  store float %sc15, ptr addrspace(1) %py15, align 4
  br label %stn15
stn15:
  br label %exit

exit:
  ret void
}

; ============================================================================
; ds41_gemm_q4k_b5_w32 — Q4_K Batched B=1..5 GEMM (144 B / 256 elems, 4 rows/WG, WG=128)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q4k_b5_w32(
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
  %lane64 = zext i32 %lane to i64
  %x_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 0
  %x_stride = add i64 %K64, 0
  %y_stride = add i64 %M64, 0
  %y_off  = add i64 %row64, 0

  %cb0 = icmp ult i32 0, %B
  %xb0_off = mul i64 0, %x_stride
  %xb0_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb0_off
  %xb0 = select i1 %cb0, ptr addrspace(1) %xb0_raw, ptr addrspace(1) %x_base
  %cb1 = icmp ult i32 1, %B
  %xb1_off = mul i64 1, %x_stride
  %xb1_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb1_off
  %xb1 = select i1 %cb1, ptr addrspace(1) %xb1_raw, ptr addrspace(1) %x_base
  %cb2 = icmp ult i32 2, %B
  %xb2_off = mul i64 2, %x_stride
  %xb2_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb2_off
  %xb2 = select i1 %cb2, ptr addrspace(1) %xb2_raw, ptr addrspace(1) %x_base
  %cb3 = icmp ult i32 3, %B
  %xb3_off = mul i64 3, %x_stride
  %xb3_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb3_off
  %xb3 = select i1 %cb3, ptr addrspace(1) %xb3_raw, ptr addrspace(1) %x_base
  %cb4 = icmp ult i32 4, %B
  %xb4_off = mul i64 4, %x_stride
  %xb4_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb4_off
  %xb4 = select i1 %cb4, ptr addrspace(1) %xb4_raw, ptr addrspace(1) %x_base
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_7, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_7, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_7, %loop ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_7, %loop ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_7, %loop ]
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

  %pql0_b = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pql0   = getelementptr inbounds i8, ptr addrspace(1) %pql0_b, i64 %lane64
  %pql1   = getelementptr inbounds i8, ptr addrspace(1) %pql0, i64 32
  %pql2   = getelementptr inbounds i8, ptr addrspace(1) %pql0, i64 64
  %pql3   = getelementptr inbounds i8, ptr addrspace(1) %pql0, i64 96
  %ql0_b  = load i8, ptr addrspace(1) %pql0, align 1
  %ql1_b  = load i8, ptr addrspace(1) %pql1, align 1
  %ql2_b  = load i8, ptr addrspace(1) %pql2, align 1
  %ql3_b  = load i8, ptr addrspace(1) %pql3, align 1
  %ql0    = zext i8 %ql0_b to i32
  %ql1    = zext i8 %ql1_b to i32
  %ql2    = zext i8 %ql2_b to i32
  %ql3    = zext i8 %ql3_b to i32

  ; Unpack all 8 (scale, min) pairs identically to GGML Q4_K / Q5_K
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

  %k_blk = shl i32 %bi, 8
  %k0_32 = add i32 %k_blk, %lane
  %k0_64 = zext i32 %k0_32 to i64

  %q0 = and i32 %ql0, 15
  %sf0 = uitofp i32 %s0i to float
  %mf0 = uitofp i32 %m0i to float
  %dd0 = fmul float %d, %sf0
  %mm0 = fmul float %dmin, %mf0
  %qf0 = uitofp i32 %q0 to float
  %wt0 = fmul float %dd0, %qf0
  %w0  = fsub float %wt0, %mm0
  %q1 = lshr i32 %ql0, 4
  %sf1 = uitofp i32 %s1i to float
  %mf1 = uitofp i32 %m1i to float
  %dd1 = fmul float %d, %sf1
  %mm1 = fmul float %dmin, %mf1
  %qf1 = uitofp i32 %q1 to float
  %wt1 = fmul float %dd1, %qf1
  %w1  = fsub float %wt1, %mm1
  %q2 = and i32 %ql1, 15
  %sf2 = uitofp i32 %s2i to float
  %mf2 = uitofp i32 %m2i to float
  %dd2 = fmul float %d, %sf2
  %mm2 = fmul float %dmin, %mf2
  %qf2 = uitofp i32 %q2 to float
  %wt2 = fmul float %dd2, %qf2
  %w2  = fsub float %wt2, %mm2
  %q3 = lshr i32 %ql1, 4
  %sf3 = uitofp i32 %s3i to float
  %mf3 = uitofp i32 %m3i to float
  %dd3 = fmul float %d, %sf3
  %mm3 = fmul float %dmin, %mf3
  %qf3 = uitofp i32 %q3 to float
  %wt3 = fmul float %dd3, %qf3
  %w3  = fsub float %wt3, %mm3
  %q4 = and i32 %ql2, 15
  %sf4 = uitofp i32 %s4i to float
  %mf4 = uitofp i32 %m4i to float
  %dd4 = fmul float %d, %sf4
  %mm4 = fmul float %dmin, %mf4
  %qf4 = uitofp i32 %q4 to float
  %wt4 = fmul float %dd4, %qf4
  %w4  = fsub float %wt4, %mm4
  %q5 = lshr i32 %ql2, 4
  %sf5 = uitofp i32 %s5i to float
  %mf5 = uitofp i32 %m5i to float
  %dd5 = fmul float %d, %sf5
  %mm5 = fmul float %dmin, %mf5
  %qf5 = uitofp i32 %q5 to float
  %wt5 = fmul float %dd5, %qf5
  %w5  = fsub float %wt5, %mm5
  %q6 = and i32 %ql3, 15
  %sf6 = uitofp i32 %s6i to float
  %mf6 = uitofp i32 %m6i to float
  %dd6 = fmul float %d, %sf6
  %mm6 = fmul float %dmin, %mf6
  %qf6 = uitofp i32 %q6 to float
  %wt6 = fmul float %dd6, %qf6
  %w6  = fsub float %wt6, %mm6
  %q7 = lshr i32 %ql3, 4
  %sf7 = uitofp i32 %s7i to float
  %mf7 = uitofp i32 %m7i to float
  %dd7 = fmul float %d, %sf7
  %mm7 = fmul float %dmin, %mf7
  %qf7 = uitofp i32 %q7 to float
  %wt7 = fmul float %dd7, %qf7
  %w7  = fsub float %wt7, %mm7
  %px0_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %k0_64
  %xv0_0 = load float, ptr addrspace(1) %px0_0, align 4
  %a0_0 = call float @llvm.fma.f32(float %w0, float %xv0_0, float %a0)
  %px0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 32
  %xv0_1 = load float, ptr addrspace(1) %px0_1, align 4
  %a0_1 = call float @llvm.fma.f32(float %w1, float %xv0_1, float %a0_0)
  %px0_2 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 64
  %xv0_2 = load float, ptr addrspace(1) %px0_2, align 4
  %a0_2 = call float @llvm.fma.f32(float %w2, float %xv0_2, float %a0_1)
  %px0_3 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 96
  %xv0_3 = load float, ptr addrspace(1) %px0_3, align 4
  %a0_3 = call float @llvm.fma.f32(float %w3, float %xv0_3, float %a0_2)
  %px0_4 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 128
  %xv0_4 = load float, ptr addrspace(1) %px0_4, align 4
  %a0_4 = call float @llvm.fma.f32(float %w4, float %xv0_4, float %a0_3)
  %px0_5 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 160
  %xv0_5 = load float, ptr addrspace(1) %px0_5, align 4
  %a0_5 = call float @llvm.fma.f32(float %w5, float %xv0_5, float %a0_4)
  %px0_6 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 192
  %xv0_6 = load float, ptr addrspace(1) %px0_6, align 4
  %a0_6 = call float @llvm.fma.f32(float %w6, float %xv0_6, float %a0_5)
  %px0_7 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 224
  %xv0_7 = load float, ptr addrspace(1) %px0_7, align 4
  %a0_7 = call float @llvm.fma.f32(float %w7, float %xv0_7, float %a0_6)
  %px1_0 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %k0_64
  %xv1_0 = load float, ptr addrspace(1) %px1_0, align 4
  %a1_0 = call float @llvm.fma.f32(float %w0, float %xv1_0, float %a1)
  %px1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 32
  %xv1_1 = load float, ptr addrspace(1) %px1_1, align 4
  %a1_1 = call float @llvm.fma.f32(float %w1, float %xv1_1, float %a1_0)
  %px1_2 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 64
  %xv1_2 = load float, ptr addrspace(1) %px1_2, align 4
  %a1_2 = call float @llvm.fma.f32(float %w2, float %xv1_2, float %a1_1)
  %px1_3 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 96
  %xv1_3 = load float, ptr addrspace(1) %px1_3, align 4
  %a1_3 = call float @llvm.fma.f32(float %w3, float %xv1_3, float %a1_2)
  %px1_4 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 128
  %xv1_4 = load float, ptr addrspace(1) %px1_4, align 4
  %a1_4 = call float @llvm.fma.f32(float %w4, float %xv1_4, float %a1_3)
  %px1_5 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 160
  %xv1_5 = load float, ptr addrspace(1) %px1_5, align 4
  %a1_5 = call float @llvm.fma.f32(float %w5, float %xv1_5, float %a1_4)
  %px1_6 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 192
  %xv1_6 = load float, ptr addrspace(1) %px1_6, align 4
  %a1_6 = call float @llvm.fma.f32(float %w6, float %xv1_6, float %a1_5)
  %px1_7 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 224
  %xv1_7 = load float, ptr addrspace(1) %px1_7, align 4
  %a1_7 = call float @llvm.fma.f32(float %w7, float %xv1_7, float %a1_6)
  %px2_0 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %k0_64
  %xv2_0 = load float, ptr addrspace(1) %px2_0, align 4
  %a2_0 = call float @llvm.fma.f32(float %w0, float %xv2_0, float %a2)
  %px2_1 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 32
  %xv2_1 = load float, ptr addrspace(1) %px2_1, align 4
  %a2_1 = call float @llvm.fma.f32(float %w1, float %xv2_1, float %a2_0)
  %px2_2 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 64
  %xv2_2 = load float, ptr addrspace(1) %px2_2, align 4
  %a2_2 = call float @llvm.fma.f32(float %w2, float %xv2_2, float %a2_1)
  %px2_3 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 96
  %xv2_3 = load float, ptr addrspace(1) %px2_3, align 4
  %a2_3 = call float @llvm.fma.f32(float %w3, float %xv2_3, float %a2_2)
  %px2_4 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 128
  %xv2_4 = load float, ptr addrspace(1) %px2_4, align 4
  %a2_4 = call float @llvm.fma.f32(float %w4, float %xv2_4, float %a2_3)
  %px2_5 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 160
  %xv2_5 = load float, ptr addrspace(1) %px2_5, align 4
  %a2_5 = call float @llvm.fma.f32(float %w5, float %xv2_5, float %a2_4)
  %px2_6 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 192
  %xv2_6 = load float, ptr addrspace(1) %px2_6, align 4
  %a2_6 = call float @llvm.fma.f32(float %w6, float %xv2_6, float %a2_5)
  %px2_7 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 224
  %xv2_7 = load float, ptr addrspace(1) %px2_7, align 4
  %a2_7 = call float @llvm.fma.f32(float %w7, float %xv2_7, float %a2_6)
  %px3_0 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %k0_64
  %xv3_0 = load float, ptr addrspace(1) %px3_0, align 4
  %a3_0 = call float @llvm.fma.f32(float %w0, float %xv3_0, float %a3)
  %px3_1 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 32
  %xv3_1 = load float, ptr addrspace(1) %px3_1, align 4
  %a3_1 = call float @llvm.fma.f32(float %w1, float %xv3_1, float %a3_0)
  %px3_2 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 64
  %xv3_2 = load float, ptr addrspace(1) %px3_2, align 4
  %a3_2 = call float @llvm.fma.f32(float %w2, float %xv3_2, float %a3_1)
  %px3_3 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 96
  %xv3_3 = load float, ptr addrspace(1) %px3_3, align 4
  %a3_3 = call float @llvm.fma.f32(float %w3, float %xv3_3, float %a3_2)
  %px3_4 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 128
  %xv3_4 = load float, ptr addrspace(1) %px3_4, align 4
  %a3_4 = call float @llvm.fma.f32(float %w4, float %xv3_4, float %a3_3)
  %px3_5 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 160
  %xv3_5 = load float, ptr addrspace(1) %px3_5, align 4
  %a3_5 = call float @llvm.fma.f32(float %w5, float %xv3_5, float %a3_4)
  %px3_6 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 192
  %xv3_6 = load float, ptr addrspace(1) %px3_6, align 4
  %a3_6 = call float @llvm.fma.f32(float %w6, float %xv3_6, float %a3_5)
  %px3_7 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 224
  %xv3_7 = load float, ptr addrspace(1) %px3_7, align 4
  %a3_7 = call float @llvm.fma.f32(float %w7, float %xv3_7, float %a3_6)
  %px4_0 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %k0_64
  %xv4_0 = load float, ptr addrspace(1) %px4_0, align 4
  %a4_0 = call float @llvm.fma.f32(float %w0, float %xv4_0, float %a4)
  %px4_1 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 32
  %xv4_1 = load float, ptr addrspace(1) %px4_1, align 4
  %a4_1 = call float @llvm.fma.f32(float %w1, float %xv4_1, float %a4_0)
  %px4_2 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 64
  %xv4_2 = load float, ptr addrspace(1) %px4_2, align 4
  %a4_2 = call float @llvm.fma.f32(float %w2, float %xv4_2, float %a4_1)
  %px4_3 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 96
  %xv4_3 = load float, ptr addrspace(1) %px4_3, align 4
  %a4_3 = call float @llvm.fma.f32(float %w3, float %xv4_3, float %a4_2)
  %px4_4 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 128
  %xv4_4 = load float, ptr addrspace(1) %px4_4, align 4
  %a4_4 = call float @llvm.fma.f32(float %w4, float %xv4_4, float %a4_3)
  %px4_5 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 160
  %xv4_5 = load float, ptr addrspace(1) %px4_5, align 4
  %a4_5 = call float @llvm.fma.f32(float %w5, float %xv4_5, float %a4_4)
  %px4_6 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 192
  %xv4_6 = load float, ptr addrspace(1) %px4_6, align 4
  %a4_6 = call float @llvm.fma.f32(float %w6, float %xv4_6, float %a4_5)
  %px4_7 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 224
  %xv4_7 = load float, ptr addrspace(1) %px4_7, align 4
  %a4_7 = call float @llvm.fma.f32(float %w7, float %xv4_7, float %a4_6)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %r0 = call float @w4_wave32_sum(float %a0_7)
  %r1 = call float @w4_wave32_sum(float %a1_7)
  %r2 = call float @w4_wave32_sum(float %a2_7)
  %r3 = call float @w4_wave32_sum(float %a3_7)
  %r4 = call float @w4_wave32_sum(float %a4_7)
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
; ds41_gemm_q4k_grp_b5_w32 — Q4_K Batched B=1..5 GEMM (144 B / 256 elems, 4 rows/WG, WG=128)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q4k_grp_b5_w32(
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
  %lane64 = zext i32 %lane to i64
  %x_grp_off = mul i64 %grp64, %Kg64
  %x_base   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x_grp_off
  %x_stride = mul i64 %G64, %Kg64
  %y_stride = add i64 %Mtot64, 0
  %y_off    = add i64 %grow64, 0

  %cb0 = icmp ult i32 0, %B
  %xb0_off = mul i64 0, %x_stride
  %xb0_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb0_off
  %xb0 = select i1 %cb0, ptr addrspace(1) %xb0_raw, ptr addrspace(1) %x_base
  %cb1 = icmp ult i32 1, %B
  %xb1_off = mul i64 1, %x_stride
  %xb1_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb1_off
  %xb1 = select i1 %cb1, ptr addrspace(1) %xb1_raw, ptr addrspace(1) %x_base
  %cb2 = icmp ult i32 2, %B
  %xb2_off = mul i64 2, %x_stride
  %xb2_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb2_off
  %xb2 = select i1 %cb2, ptr addrspace(1) %xb2_raw, ptr addrspace(1) %x_base
  %cb3 = icmp ult i32 3, %B
  %xb3_off = mul i64 3, %x_stride
  %xb3_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb3_off
  %xb3 = select i1 %cb3, ptr addrspace(1) %xb3_raw, ptr addrspace(1) %x_base
  %cb4 = icmp ult i32 4, %B
  %xb4_off = mul i64 4, %x_stride
  %xb4_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb4_off
  %xb4 = select i1 %cb4, ptr addrspace(1) %xb4_raw, ptr addrspace(1) %x_base
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_7, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_7, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_7, %loop ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_7, %loop ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_7, %loop ]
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

  %pql0_b = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pql0   = getelementptr inbounds i8, ptr addrspace(1) %pql0_b, i64 %lane64
  %pql1   = getelementptr inbounds i8, ptr addrspace(1) %pql0, i64 32
  %pql2   = getelementptr inbounds i8, ptr addrspace(1) %pql0, i64 64
  %pql3   = getelementptr inbounds i8, ptr addrspace(1) %pql0, i64 96
  %ql0_b  = load i8, ptr addrspace(1) %pql0, align 1
  %ql1_b  = load i8, ptr addrspace(1) %pql1, align 1
  %ql2_b  = load i8, ptr addrspace(1) %pql2, align 1
  %ql3_b  = load i8, ptr addrspace(1) %pql3, align 1
  %ql0    = zext i8 %ql0_b to i32
  %ql1    = zext i8 %ql1_b to i32
  %ql2    = zext i8 %ql2_b to i32
  %ql3    = zext i8 %ql3_b to i32

  ; Unpack all 8 (scale, min) pairs identically to GGML Q4_K / Q5_K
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

  %k_blk = shl i32 %bi, 8
  %k0_32 = add i32 %k_blk, %lane
  %k0_64 = zext i32 %k0_32 to i64

  %q0 = and i32 %ql0, 15
  %sf0 = uitofp i32 %s0i to float
  %mf0 = uitofp i32 %m0i to float
  %dd0 = fmul float %d, %sf0
  %mm0 = fmul float %dmin, %mf0
  %qf0 = uitofp i32 %q0 to float
  %wt0 = fmul float %dd0, %qf0
  %w0  = fsub float %wt0, %mm0
  %q1 = lshr i32 %ql0, 4
  %sf1 = uitofp i32 %s1i to float
  %mf1 = uitofp i32 %m1i to float
  %dd1 = fmul float %d, %sf1
  %mm1 = fmul float %dmin, %mf1
  %qf1 = uitofp i32 %q1 to float
  %wt1 = fmul float %dd1, %qf1
  %w1  = fsub float %wt1, %mm1
  %q2 = and i32 %ql1, 15
  %sf2 = uitofp i32 %s2i to float
  %mf2 = uitofp i32 %m2i to float
  %dd2 = fmul float %d, %sf2
  %mm2 = fmul float %dmin, %mf2
  %qf2 = uitofp i32 %q2 to float
  %wt2 = fmul float %dd2, %qf2
  %w2  = fsub float %wt2, %mm2
  %q3 = lshr i32 %ql1, 4
  %sf3 = uitofp i32 %s3i to float
  %mf3 = uitofp i32 %m3i to float
  %dd3 = fmul float %d, %sf3
  %mm3 = fmul float %dmin, %mf3
  %qf3 = uitofp i32 %q3 to float
  %wt3 = fmul float %dd3, %qf3
  %w3  = fsub float %wt3, %mm3
  %q4 = and i32 %ql2, 15
  %sf4 = uitofp i32 %s4i to float
  %mf4 = uitofp i32 %m4i to float
  %dd4 = fmul float %d, %sf4
  %mm4 = fmul float %dmin, %mf4
  %qf4 = uitofp i32 %q4 to float
  %wt4 = fmul float %dd4, %qf4
  %w4  = fsub float %wt4, %mm4
  %q5 = lshr i32 %ql2, 4
  %sf5 = uitofp i32 %s5i to float
  %mf5 = uitofp i32 %m5i to float
  %dd5 = fmul float %d, %sf5
  %mm5 = fmul float %dmin, %mf5
  %qf5 = uitofp i32 %q5 to float
  %wt5 = fmul float %dd5, %qf5
  %w5  = fsub float %wt5, %mm5
  %q6 = and i32 %ql3, 15
  %sf6 = uitofp i32 %s6i to float
  %mf6 = uitofp i32 %m6i to float
  %dd6 = fmul float %d, %sf6
  %mm6 = fmul float %dmin, %mf6
  %qf6 = uitofp i32 %q6 to float
  %wt6 = fmul float %dd6, %qf6
  %w6  = fsub float %wt6, %mm6
  %q7 = lshr i32 %ql3, 4
  %sf7 = uitofp i32 %s7i to float
  %mf7 = uitofp i32 %m7i to float
  %dd7 = fmul float %d, %sf7
  %mm7 = fmul float %dmin, %mf7
  %qf7 = uitofp i32 %q7 to float
  %wt7 = fmul float %dd7, %qf7
  %w7  = fsub float %wt7, %mm7
  %px0_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %k0_64
  %xv0_0 = load float, ptr addrspace(1) %px0_0, align 4
  %a0_0 = call float @llvm.fma.f32(float %w0, float %xv0_0, float %a0)
  %px0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 32
  %xv0_1 = load float, ptr addrspace(1) %px0_1, align 4
  %a0_1 = call float @llvm.fma.f32(float %w1, float %xv0_1, float %a0_0)
  %px0_2 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 64
  %xv0_2 = load float, ptr addrspace(1) %px0_2, align 4
  %a0_2 = call float @llvm.fma.f32(float %w2, float %xv0_2, float %a0_1)
  %px0_3 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 96
  %xv0_3 = load float, ptr addrspace(1) %px0_3, align 4
  %a0_3 = call float @llvm.fma.f32(float %w3, float %xv0_3, float %a0_2)
  %px0_4 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 128
  %xv0_4 = load float, ptr addrspace(1) %px0_4, align 4
  %a0_4 = call float @llvm.fma.f32(float %w4, float %xv0_4, float %a0_3)
  %px0_5 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 160
  %xv0_5 = load float, ptr addrspace(1) %px0_5, align 4
  %a0_5 = call float @llvm.fma.f32(float %w5, float %xv0_5, float %a0_4)
  %px0_6 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 192
  %xv0_6 = load float, ptr addrspace(1) %px0_6, align 4
  %a0_6 = call float @llvm.fma.f32(float %w6, float %xv0_6, float %a0_5)
  %px0_7 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 224
  %xv0_7 = load float, ptr addrspace(1) %px0_7, align 4
  %a0_7 = call float @llvm.fma.f32(float %w7, float %xv0_7, float %a0_6)
  %px1_0 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %k0_64
  %xv1_0 = load float, ptr addrspace(1) %px1_0, align 4
  %a1_0 = call float @llvm.fma.f32(float %w0, float %xv1_0, float %a1)
  %px1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 32
  %xv1_1 = load float, ptr addrspace(1) %px1_1, align 4
  %a1_1 = call float @llvm.fma.f32(float %w1, float %xv1_1, float %a1_0)
  %px1_2 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 64
  %xv1_2 = load float, ptr addrspace(1) %px1_2, align 4
  %a1_2 = call float @llvm.fma.f32(float %w2, float %xv1_2, float %a1_1)
  %px1_3 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 96
  %xv1_3 = load float, ptr addrspace(1) %px1_3, align 4
  %a1_3 = call float @llvm.fma.f32(float %w3, float %xv1_3, float %a1_2)
  %px1_4 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 128
  %xv1_4 = load float, ptr addrspace(1) %px1_4, align 4
  %a1_4 = call float @llvm.fma.f32(float %w4, float %xv1_4, float %a1_3)
  %px1_5 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 160
  %xv1_5 = load float, ptr addrspace(1) %px1_5, align 4
  %a1_5 = call float @llvm.fma.f32(float %w5, float %xv1_5, float %a1_4)
  %px1_6 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 192
  %xv1_6 = load float, ptr addrspace(1) %px1_6, align 4
  %a1_6 = call float @llvm.fma.f32(float %w6, float %xv1_6, float %a1_5)
  %px1_7 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 224
  %xv1_7 = load float, ptr addrspace(1) %px1_7, align 4
  %a1_7 = call float @llvm.fma.f32(float %w7, float %xv1_7, float %a1_6)
  %px2_0 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %k0_64
  %xv2_0 = load float, ptr addrspace(1) %px2_0, align 4
  %a2_0 = call float @llvm.fma.f32(float %w0, float %xv2_0, float %a2)
  %px2_1 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 32
  %xv2_1 = load float, ptr addrspace(1) %px2_1, align 4
  %a2_1 = call float @llvm.fma.f32(float %w1, float %xv2_1, float %a2_0)
  %px2_2 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 64
  %xv2_2 = load float, ptr addrspace(1) %px2_2, align 4
  %a2_2 = call float @llvm.fma.f32(float %w2, float %xv2_2, float %a2_1)
  %px2_3 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 96
  %xv2_3 = load float, ptr addrspace(1) %px2_3, align 4
  %a2_3 = call float @llvm.fma.f32(float %w3, float %xv2_3, float %a2_2)
  %px2_4 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 128
  %xv2_4 = load float, ptr addrspace(1) %px2_4, align 4
  %a2_4 = call float @llvm.fma.f32(float %w4, float %xv2_4, float %a2_3)
  %px2_5 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 160
  %xv2_5 = load float, ptr addrspace(1) %px2_5, align 4
  %a2_5 = call float @llvm.fma.f32(float %w5, float %xv2_5, float %a2_4)
  %px2_6 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 192
  %xv2_6 = load float, ptr addrspace(1) %px2_6, align 4
  %a2_6 = call float @llvm.fma.f32(float %w6, float %xv2_6, float %a2_5)
  %px2_7 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 224
  %xv2_7 = load float, ptr addrspace(1) %px2_7, align 4
  %a2_7 = call float @llvm.fma.f32(float %w7, float %xv2_7, float %a2_6)
  %px3_0 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %k0_64
  %xv3_0 = load float, ptr addrspace(1) %px3_0, align 4
  %a3_0 = call float @llvm.fma.f32(float %w0, float %xv3_0, float %a3)
  %px3_1 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 32
  %xv3_1 = load float, ptr addrspace(1) %px3_1, align 4
  %a3_1 = call float @llvm.fma.f32(float %w1, float %xv3_1, float %a3_0)
  %px3_2 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 64
  %xv3_2 = load float, ptr addrspace(1) %px3_2, align 4
  %a3_2 = call float @llvm.fma.f32(float %w2, float %xv3_2, float %a3_1)
  %px3_3 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 96
  %xv3_3 = load float, ptr addrspace(1) %px3_3, align 4
  %a3_3 = call float @llvm.fma.f32(float %w3, float %xv3_3, float %a3_2)
  %px3_4 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 128
  %xv3_4 = load float, ptr addrspace(1) %px3_4, align 4
  %a3_4 = call float @llvm.fma.f32(float %w4, float %xv3_4, float %a3_3)
  %px3_5 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 160
  %xv3_5 = load float, ptr addrspace(1) %px3_5, align 4
  %a3_5 = call float @llvm.fma.f32(float %w5, float %xv3_5, float %a3_4)
  %px3_6 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 192
  %xv3_6 = load float, ptr addrspace(1) %px3_6, align 4
  %a3_6 = call float @llvm.fma.f32(float %w6, float %xv3_6, float %a3_5)
  %px3_7 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 224
  %xv3_7 = load float, ptr addrspace(1) %px3_7, align 4
  %a3_7 = call float @llvm.fma.f32(float %w7, float %xv3_7, float %a3_6)
  %px4_0 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %k0_64
  %xv4_0 = load float, ptr addrspace(1) %px4_0, align 4
  %a4_0 = call float @llvm.fma.f32(float %w0, float %xv4_0, float %a4)
  %px4_1 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 32
  %xv4_1 = load float, ptr addrspace(1) %px4_1, align 4
  %a4_1 = call float @llvm.fma.f32(float %w1, float %xv4_1, float %a4_0)
  %px4_2 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 64
  %xv4_2 = load float, ptr addrspace(1) %px4_2, align 4
  %a4_2 = call float @llvm.fma.f32(float %w2, float %xv4_2, float %a4_1)
  %px4_3 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 96
  %xv4_3 = load float, ptr addrspace(1) %px4_3, align 4
  %a4_3 = call float @llvm.fma.f32(float %w3, float %xv4_3, float %a4_2)
  %px4_4 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 128
  %xv4_4 = load float, ptr addrspace(1) %px4_4, align 4
  %a4_4 = call float @llvm.fma.f32(float %w4, float %xv4_4, float %a4_3)
  %px4_5 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 160
  %xv4_5 = load float, ptr addrspace(1) %px4_5, align 4
  %a4_5 = call float @llvm.fma.f32(float %w5, float %xv4_5, float %a4_4)
  %px4_6 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 192
  %xv4_6 = load float, ptr addrspace(1) %px4_6, align 4
  %a4_6 = call float @llvm.fma.f32(float %w6, float %xv4_6, float %a4_5)
  %px4_7 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 224
  %xv4_7 = load float, ptr addrspace(1) %px4_7, align 4
  %a4_7 = call float @llvm.fma.f32(float %w7, float %xv4_7, float %a4_6)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %r0 = call float @w4_wave32_sum(float %a0_7)
  %r1 = call float @w4_wave32_sum(float %a1_7)
  %r2 = call float @w4_wave32_sum(float %a2_7)
  %r3 = call float @w4_wave32_sum(float %a3_7)
  %r4 = call float @w4_wave32_sum(float %a4_7)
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
; 7. ds41_gemm_q2k_b5_w32 — Q2_K Masked Batched B=1..5 GEMM (84 B / 256 elems)
;    block_q2_K: scales[16]@0, qs[64]@16, d@80 (f16), dmin@82 (f16)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q2k_b5_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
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
  %row_b  = mul i64 %nb64, 84
  %w_off  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %lane64 = zext i32 %lane to i64
  %hid    = lshr i32 %lane, 4
  %hid64  = zext i32 %hid to i64

  %bm0 = and i32 %mask, 1
  %cb0 = icmp ne i32 %bm0, 0
  %xb0_off = mul i64 0, %K64
  %xb0_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb0_off
  %xb0 = select i1 %cb0, ptr addrspace(1) %xb0_raw, ptr addrspace(1) %x
  %bm1 = and i32 %mask, 2
  %cb1 = icmp ne i32 %bm1, 0
  %xb1_off = mul i64 1, %K64
  %xb1_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb1_off
  %xb1 = select i1 %cb1, ptr addrspace(1) %xb1_raw, ptr addrspace(1) %x
  %bm2 = and i32 %mask, 4
  %cb2 = icmp ne i32 %bm2, 0
  %xb2_off = mul i64 2, %K64
  %xb2_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb2_off
  %xb2 = select i1 %cb2, ptr addrspace(1) %xb2_raw, ptr addrspace(1) %x
  %bm3 = and i32 %mask, 8
  %cb3 = icmp ne i32 %bm3, 0
  %xb3_off = mul i64 3, %K64
  %xb3_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb3_off
  %xb3 = select i1 %cb3, ptr addrspace(1) %xb3_raw, ptr addrspace(1) %x
  %bm4 = and i32 %mask, 16
  %cb4 = icmp ne i32 %bm4, 0
  %xb4_off = mul i64 4, %K64
  %xb4_raw = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xb4_off
  %xb4 = select i1 %cb4, ptr addrspace(1) %xb4_raw, ptr addrspace(1) %x
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_7, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_7, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_7, %loop ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_7, %loop ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_7, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 84
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %pd   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 82
  %d    = call float @w4_load_f16(ptr addrspace(1) %pd)
  %dmin = call float @w4_load_f16(ptr addrspace(1) %pdm)

  %pqs0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pq0  = getelementptr inbounds i8, ptr addrspace(1) %pqs0, i64 %lane64
  %pq1  = getelementptr inbounds i8, ptr addrspace(1) %pq0, i64 32
  %qb0  = load i8, ptr addrspace(1) %pq0, align 1
  %qb1  = load i8, ptr addrspace(1) %pq1, align 1
  %q32_0 = zext i8 %qb0 to i32
  %q32_1 = zext i8 %qb1 to i32

  %k_blk = shl i32 %bi, 8
  %k0_32 = add i32 %k_blk, %lane
  %k0_64 = zext i32 %k0_32 to i64

  %psc_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 0
  %pscl_0 = getelementptr inbounds i8, ptr addrspace(1) %psc_0, i64 %hid64
  %scb_0 = load i8, ptr addrspace(1) %pscl_0, align 1
  %sc32_0 = zext i8 %scb_0 to i32
  %s_0 = and i32 %sc32_0, 15
  %m_0 = lshr i32 %sc32_0, 4
  %sf_0 = uitofp i32 %s_0 to float
  %mf_0 = uitofp i32 %m_0 to float
  %dd_0 = fmul float %d, %sf_0
  %mm_0 = fmul float %dmin, %mf_0
  %qv_0 = and i32 %q32_0, 3
  %qf_0 = uitofp i32 %qv_0 to float
  %wt_0 = fmul float %dd_0, %qf_0
  %wv_0 = fsub float %wt_0, %mm_0
  %psc_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %pscl_1 = getelementptr inbounds i8, ptr addrspace(1) %psc_1, i64 %hid64
  %scb_1 = load i8, ptr addrspace(1) %pscl_1, align 1
  %sc32_1 = zext i8 %scb_1 to i32
  %s_1 = and i32 %sc32_1, 15
  %m_1 = lshr i32 %sc32_1, 4
  %sf_1 = uitofp i32 %s_1 to float
  %mf_1 = uitofp i32 %m_1 to float
  %dd_1 = fmul float %d, %sf_1
  %mm_1 = fmul float %dmin, %mf_1
  %qr_1 = lshr i32 %q32_0, 2
  %qv_1 = and i32 %qr_1, 3
  %qf_1 = uitofp i32 %qv_1 to float
  %wt_1 = fmul float %dd_1, %qf_1
  %wv_1 = fsub float %wt_1, %mm_1
  %psc_2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %pscl_2 = getelementptr inbounds i8, ptr addrspace(1) %psc_2, i64 %hid64
  %scb_2 = load i8, ptr addrspace(1) %pscl_2, align 1
  %sc32_2 = zext i8 %scb_2 to i32
  %s_2 = and i32 %sc32_2, 15
  %m_2 = lshr i32 %sc32_2, 4
  %sf_2 = uitofp i32 %s_2 to float
  %mf_2 = uitofp i32 %m_2 to float
  %dd_2 = fmul float %d, %sf_2
  %mm_2 = fmul float %dmin, %mf_2
  %qr_2 = lshr i32 %q32_0, 4
  %qv_2 = and i32 %qr_2, 3
  %qf_2 = uitofp i32 %qv_2 to float
  %wt_2 = fmul float %dd_2, %qf_2
  %wv_2 = fsub float %wt_2, %mm_2
  %psc_3 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 6
  %pscl_3 = getelementptr inbounds i8, ptr addrspace(1) %psc_3, i64 %hid64
  %scb_3 = load i8, ptr addrspace(1) %pscl_3, align 1
  %sc32_3 = zext i8 %scb_3 to i32
  %s_3 = and i32 %sc32_3, 15
  %m_3 = lshr i32 %sc32_3, 4
  %sf_3 = uitofp i32 %s_3 to float
  %mf_3 = uitofp i32 %m_3 to float
  %dd_3 = fmul float %d, %sf_3
  %mm_3 = fmul float %dmin, %mf_3
  %qr_3 = lshr i32 %q32_0, 6
  %qv_3 = and i32 %qr_3, 3
  %qf_3 = uitofp i32 %qv_3 to float
  %wt_3 = fmul float %dd_3, %qf_3
  %wv_3 = fsub float %wt_3, %mm_3
  %psc_4 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %pscl_4 = getelementptr inbounds i8, ptr addrspace(1) %psc_4, i64 %hid64
  %scb_4 = load i8, ptr addrspace(1) %pscl_4, align 1
  %sc32_4 = zext i8 %scb_4 to i32
  %s_4 = and i32 %sc32_4, 15
  %m_4 = lshr i32 %sc32_4, 4
  %sf_4 = uitofp i32 %s_4 to float
  %mf_4 = uitofp i32 %m_4 to float
  %dd_4 = fmul float %d, %sf_4
  %mm_4 = fmul float %dmin, %mf_4
  %qv_4 = and i32 %q32_1, 3
  %qf_4 = uitofp i32 %qv_4 to float
  %wt_4 = fmul float %dd_4, %qf_4
  %wv_4 = fsub float %wt_4, %mm_4
  %psc_5 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 10
  %pscl_5 = getelementptr inbounds i8, ptr addrspace(1) %psc_5, i64 %hid64
  %scb_5 = load i8, ptr addrspace(1) %pscl_5, align 1
  %sc32_5 = zext i8 %scb_5 to i32
  %s_5 = and i32 %sc32_5, 15
  %m_5 = lshr i32 %sc32_5, 4
  %sf_5 = uitofp i32 %s_5 to float
  %mf_5 = uitofp i32 %m_5 to float
  %dd_5 = fmul float %d, %sf_5
  %mm_5 = fmul float %dmin, %mf_5
  %qr_5 = lshr i32 %q32_1, 2
  %qv_5 = and i32 %qr_5, 3
  %qf_5 = uitofp i32 %qv_5 to float
  %wt_5 = fmul float %dd_5, %qf_5
  %wv_5 = fsub float %wt_5, %mm_5
  %psc_6 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %pscl_6 = getelementptr inbounds i8, ptr addrspace(1) %psc_6, i64 %hid64
  %scb_6 = load i8, ptr addrspace(1) %pscl_6, align 1
  %sc32_6 = zext i8 %scb_6 to i32
  %s_6 = and i32 %sc32_6, 15
  %m_6 = lshr i32 %sc32_6, 4
  %sf_6 = uitofp i32 %s_6 to float
  %mf_6 = uitofp i32 %m_6 to float
  %dd_6 = fmul float %d, %sf_6
  %mm_6 = fmul float %dmin, %mf_6
  %qr_6 = lshr i32 %q32_1, 4
  %qv_6 = and i32 %qr_6, 3
  %qf_6 = uitofp i32 %qv_6 to float
  %wt_6 = fmul float %dd_6, %qf_6
  %wv_6 = fsub float %wt_6, %mm_6
  %psc_7 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 14
  %pscl_7 = getelementptr inbounds i8, ptr addrspace(1) %psc_7, i64 %hid64
  %scb_7 = load i8, ptr addrspace(1) %pscl_7, align 1
  %sc32_7 = zext i8 %scb_7 to i32
  %s_7 = and i32 %sc32_7, 15
  %m_7 = lshr i32 %sc32_7, 4
  %sf_7 = uitofp i32 %s_7 to float
  %mf_7 = uitofp i32 %m_7 to float
  %dd_7 = fmul float %d, %sf_7
  %mm_7 = fmul float %dmin, %mf_7
  %qr_7 = lshr i32 %q32_1, 6
  %qv_7 = and i32 %qr_7, 3
  %qf_7 = uitofp i32 %qv_7 to float
  %wt_7 = fmul float %dd_7, %qf_7
  %wv_7 = fsub float %wt_7, %mm_7
  %px0_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %k0_64
  %xv0_0 = load float, ptr addrspace(1) %px0_0, align 4
  %a0_0 = call float @llvm.fma.f32(float %wv_0, float %xv0_0, float %a0)
  %px0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 32
  %xv0_1 = load float, ptr addrspace(1) %px0_1, align 4
  %a0_1 = call float @llvm.fma.f32(float %wv_1, float %xv0_1, float %a0_0)
  %px0_2 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 64
  %xv0_2 = load float, ptr addrspace(1) %px0_2, align 4
  %a0_2 = call float @llvm.fma.f32(float %wv_2, float %xv0_2, float %a0_1)
  %px0_3 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 96
  %xv0_3 = load float, ptr addrspace(1) %px0_3, align 4
  %a0_3 = call float @llvm.fma.f32(float %wv_3, float %xv0_3, float %a0_2)
  %px0_4 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 128
  %xv0_4 = load float, ptr addrspace(1) %px0_4, align 4
  %a0_4 = call float @llvm.fma.f32(float %wv_4, float %xv0_4, float %a0_3)
  %px0_5 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 160
  %xv0_5 = load float, ptr addrspace(1) %px0_5, align 4
  %a0_5 = call float @llvm.fma.f32(float %wv_5, float %xv0_5, float %a0_4)
  %px0_6 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 192
  %xv0_6 = load float, ptr addrspace(1) %px0_6, align 4
  %a0_6 = call float @llvm.fma.f32(float %wv_6, float %xv0_6, float %a0_5)
  %px0_7 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 224
  %xv0_7 = load float, ptr addrspace(1) %px0_7, align 4
  %a0_7 = call float @llvm.fma.f32(float %wv_7, float %xv0_7, float %a0_6)
  %px1_0 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %k0_64
  %xv1_0 = load float, ptr addrspace(1) %px1_0, align 4
  %a1_0 = call float @llvm.fma.f32(float %wv_0, float %xv1_0, float %a1)
  %px1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 32
  %xv1_1 = load float, ptr addrspace(1) %px1_1, align 4
  %a1_1 = call float @llvm.fma.f32(float %wv_1, float %xv1_1, float %a1_0)
  %px1_2 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 64
  %xv1_2 = load float, ptr addrspace(1) %px1_2, align 4
  %a1_2 = call float @llvm.fma.f32(float %wv_2, float %xv1_2, float %a1_1)
  %px1_3 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 96
  %xv1_3 = load float, ptr addrspace(1) %px1_3, align 4
  %a1_3 = call float @llvm.fma.f32(float %wv_3, float %xv1_3, float %a1_2)
  %px1_4 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 128
  %xv1_4 = load float, ptr addrspace(1) %px1_4, align 4
  %a1_4 = call float @llvm.fma.f32(float %wv_4, float %xv1_4, float %a1_3)
  %px1_5 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 160
  %xv1_5 = load float, ptr addrspace(1) %px1_5, align 4
  %a1_5 = call float @llvm.fma.f32(float %wv_5, float %xv1_5, float %a1_4)
  %px1_6 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 192
  %xv1_6 = load float, ptr addrspace(1) %px1_6, align 4
  %a1_6 = call float @llvm.fma.f32(float %wv_6, float %xv1_6, float %a1_5)
  %px1_7 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 224
  %xv1_7 = load float, ptr addrspace(1) %px1_7, align 4
  %a1_7 = call float @llvm.fma.f32(float %wv_7, float %xv1_7, float %a1_6)
  %px2_0 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %k0_64
  %xv2_0 = load float, ptr addrspace(1) %px2_0, align 4
  %a2_0 = call float @llvm.fma.f32(float %wv_0, float %xv2_0, float %a2)
  %px2_1 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 32
  %xv2_1 = load float, ptr addrspace(1) %px2_1, align 4
  %a2_1 = call float @llvm.fma.f32(float %wv_1, float %xv2_1, float %a2_0)
  %px2_2 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 64
  %xv2_2 = load float, ptr addrspace(1) %px2_2, align 4
  %a2_2 = call float @llvm.fma.f32(float %wv_2, float %xv2_2, float %a2_1)
  %px2_3 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 96
  %xv2_3 = load float, ptr addrspace(1) %px2_3, align 4
  %a2_3 = call float @llvm.fma.f32(float %wv_3, float %xv2_3, float %a2_2)
  %px2_4 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 128
  %xv2_4 = load float, ptr addrspace(1) %px2_4, align 4
  %a2_4 = call float @llvm.fma.f32(float %wv_4, float %xv2_4, float %a2_3)
  %px2_5 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 160
  %xv2_5 = load float, ptr addrspace(1) %px2_5, align 4
  %a2_5 = call float @llvm.fma.f32(float %wv_5, float %xv2_5, float %a2_4)
  %px2_6 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 192
  %xv2_6 = load float, ptr addrspace(1) %px2_6, align 4
  %a2_6 = call float @llvm.fma.f32(float %wv_6, float %xv2_6, float %a2_5)
  %px2_7 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 224
  %xv2_7 = load float, ptr addrspace(1) %px2_7, align 4
  %a2_7 = call float @llvm.fma.f32(float %wv_7, float %xv2_7, float %a2_6)
  %px3_0 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %k0_64
  %xv3_0 = load float, ptr addrspace(1) %px3_0, align 4
  %a3_0 = call float @llvm.fma.f32(float %wv_0, float %xv3_0, float %a3)
  %px3_1 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 32
  %xv3_1 = load float, ptr addrspace(1) %px3_1, align 4
  %a3_1 = call float @llvm.fma.f32(float %wv_1, float %xv3_1, float %a3_0)
  %px3_2 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 64
  %xv3_2 = load float, ptr addrspace(1) %px3_2, align 4
  %a3_2 = call float @llvm.fma.f32(float %wv_2, float %xv3_2, float %a3_1)
  %px3_3 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 96
  %xv3_3 = load float, ptr addrspace(1) %px3_3, align 4
  %a3_3 = call float @llvm.fma.f32(float %wv_3, float %xv3_3, float %a3_2)
  %px3_4 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 128
  %xv3_4 = load float, ptr addrspace(1) %px3_4, align 4
  %a3_4 = call float @llvm.fma.f32(float %wv_4, float %xv3_4, float %a3_3)
  %px3_5 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 160
  %xv3_5 = load float, ptr addrspace(1) %px3_5, align 4
  %a3_5 = call float @llvm.fma.f32(float %wv_5, float %xv3_5, float %a3_4)
  %px3_6 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 192
  %xv3_6 = load float, ptr addrspace(1) %px3_6, align 4
  %a3_6 = call float @llvm.fma.f32(float %wv_6, float %xv3_6, float %a3_5)
  %px3_7 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 224
  %xv3_7 = load float, ptr addrspace(1) %px3_7, align 4
  %a3_7 = call float @llvm.fma.f32(float %wv_7, float %xv3_7, float %a3_6)
  %px4_0 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %k0_64
  %xv4_0 = load float, ptr addrspace(1) %px4_0, align 4
  %a4_0 = call float @llvm.fma.f32(float %wv_0, float %xv4_0, float %a4)
  %px4_1 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 32
  %xv4_1 = load float, ptr addrspace(1) %px4_1, align 4
  %a4_1 = call float @llvm.fma.f32(float %wv_1, float %xv4_1, float %a4_0)
  %px4_2 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 64
  %xv4_2 = load float, ptr addrspace(1) %px4_2, align 4
  %a4_2 = call float @llvm.fma.f32(float %wv_2, float %xv4_2, float %a4_1)
  %px4_3 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 96
  %xv4_3 = load float, ptr addrspace(1) %px4_3, align 4
  %a4_3 = call float @llvm.fma.f32(float %wv_3, float %xv4_3, float %a4_2)
  %px4_4 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 128
  %xv4_4 = load float, ptr addrspace(1) %px4_4, align 4
  %a4_4 = call float @llvm.fma.f32(float %wv_4, float %xv4_4, float %a4_3)
  %px4_5 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 160
  %xv4_5 = load float, ptr addrspace(1) %px4_5, align 4
  %a4_5 = call float @llvm.fma.f32(float %wv_5, float %xv4_5, float %a4_4)
  %px4_6 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 192
  %xv4_6 = load float, ptr addrspace(1) %px4_6, align 4
  %a4_6 = call float @llvm.fma.f32(float %wv_6, float %xv4_6, float %a4_5)
  %px4_7 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 224
  %xv4_7 = load float, ptr addrspace(1) %px4_7, align 4
  %a4_7 = call float @llvm.fma.f32(float %wv_7, float %xv4_7, float %a4_6)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %r0 = call float @w4_wave32_sum(float %a0_7)
  %r1 = call float @w4_wave32_sum(float %a1_7)
  %r2 = call float @w4_wave32_sum(float %a2_7)
  %r3 = call float @w4_wave32_sum(float %a3_7)
  %r4 = call float @w4_wave32_sum(float %a4_7)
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
; ds41_gemv_q5k_v2_w32 — Vectorized 8x4 Q5_K GEMV (1x i32 qs + 1x i32 qh + 2x vec4 x, 2x unroll!)
; ============================================================================
define amdgpu_kernel void @ds41_gemv_q5k_v2_w32(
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
  %row_b  = mul i64 %nb64, 176
  %w_off  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 0
  %y_idx  = add i64 %row64, 0
  ; Lane mapping: sg = lane >> 3 (0..3), l4 = lane & 7 (0..7 -> 4 elems each!)
  %sg     = lshr i32 %lane, 3
  %l4     = and i32 %lane, 7
  %lane4  = shl i32 %lane, 2
  %qs_bo  = add i32 48, %lane4
  %l4_4_tmp = shl i32 %l4, 2
  %qh_bo  = add i32 16, %l4_4_tmp
  %qs_bo64 = zext i32 %qs_bo to i64
  %qh_bo64 = zext i32 %qh_bo to i64
  %sg_lo   = and i32 %sg, 1
  %sc_sh   = shl i32 %sg_lo, 4
  %is_hi_grp = icmp uge i32 %sg, 2
  %qh_sh   = shl i32 %sg, 1
  %sg64k   = shl i32 %sg, 6
  %x_l_off = add i32 %sg64k, %l4_4_tmp
  %x_l_off64 = zext i32 %x_l_off to i64
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_tail

loop2:
  %bi2  = phi i32 [ 0, %prep ], [ %bi2_n, %loop2 ]
  %acc2 = phi float [ 0.0, %prep ], [ %acc2_n, %loop2 ]
  %bi2_64 = zext i32 %bi2 to i64
  %bo0    = mul i64 %bi2_64, 176
  %blk0   = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bo0
  %blk1   = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 176
  %kb0    = shl i64 %bi2_64, 8
  %ko0    = add i64 %kb0, %x_l_off64
  %px0    = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %ko0
  %px1    = getelementptr inbounds float, ptr addrspace(1) %px0, i64 256

  ; Block 0: wave-uniform header + 1x i32 qs load (128B/wave!) + 1x i32 qh load (32B!) + 2x <4 x float> x loads!
  %d_0    = call float @w4_load_f16(ptr addrspace(1) %blk0)
  %pdm_0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 2
  %dmin_0 = call float @w4_load_f16(ptr addrspace(1) %pdm_0)
  %psc0_0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 4
  %psc1_0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 8
  %psc2_0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 12
  %sw0_0  = load i32, ptr addrspace(1) %psc0_0, align 4
  %sw1_0  = load i32, ptr addrspace(1) %psc1_0, align 4
  %sw2_0  = load i32, ptr addrspace(1) %psc2_0, align 4

  %pqs_0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qs_bo64
  %qsw_0  = load i32, ptr addrspace(1) %pqs_0, align 4
  %pqh_0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qh_bo64
  %qhw_0  = load i32, ptr addrspace(1) %pqh_0, align 4

  %pxlo_0 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 0
  %pxhi_0 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 32
  %xlo_0  = load <4 x float>, ptr addrspace(1) %pxlo_0, align 16
  %xhi_0  = load <4 x float>, ptr addrspace(1) %pxhi_0, align 16

  ; Unpack ONLY this lane's 2 sub-block scales (is0=2*grp, is1=2*grp+1)!
  ; grp in {0,1}: s0=(sw0>>sc_sh)&63, s1=(sw0>>(sc_sh+8))&63; m0=(sw1>>sc_sh)&63, m1=(sw1>>(sc_sh+8))&63
  ; grp in {2,3}: a0=(sw2>>sc_sh)&15, a1=(sw2>>(sc_sh+8))&15, hi from sw0/sw1!
  %s0_lo_0 = lshr i32 %sw0_0, %sc_sh
  %s1_lo_0 = lshr i32 %s0_lo_0, 8
  %m0_lo_0 = lshr i32 %sw1_0, %sc_sh
  %m1_lo_0 = lshr i32 %m0_lo_0, 8

  %s0_a_0  = and i32 %s0_lo_0, 63
  %s1_a_0  = and i32 %s1_lo_0, 63
  %m0_a_0  = and i32 %m0_lo_0, 63
  %m1_a_0  = and i32 %m1_lo_0, 63

  %w2_s_0  = lshr i32 %sw2_0, %sc_sh
  %w2_n_0  = lshr i32 %w2_s_0, 8
  %b0l_0   = and i32 %w2_s_0, 15
  %b0h_0   = lshr i32 %w2_s_0, 4
  %b0hm_0  = and i32 %b0h_0, 15
  %b1l_0   = and i32 %w2_n_0, 15
  %b1h_0   = lshr i32 %w2_n_0, 4
  %b1hm_0  = and i32 %b1h_0, 15

  %s0_h2_0 = lshr i32 %s0_lo_0, 2
  %s0_hm_0 = and i32 %s0_h2_0, 48
  %s0_b_0  = or i32 %b0l_0, %s0_hm_0
  %m0_h2_0 = lshr i32 %m0_lo_0, 2
  %m0_hm_0 = and i32 %m0_h2_0, 48
  %m0_b_0  = or i32 %b0hm_0, %m0_hm_0

  %s1_h2_0 = lshr i32 %s1_lo_0, 2
  %s1_hm_0 = and i32 %s1_h2_0, 48
  %s1_b_0  = or i32 %b1l_0, %s1_hm_0
  %m1_h2_0 = lshr i32 %m1_lo_0, 2
  %m1_hm_0 = and i32 %m1_h2_0, 48
  %m1_b_0  = or i32 %b1hm_0, %m1_hm_0

  %sc0i_0  = select i1 %is_hi_grp, i32 %s0_b_0, i32 %s0_a_0
  %mn0i_0  = select i1 %is_hi_grp, i32 %m0_b_0, i32 %m0_a_0
  %sc1i_0  = select i1 %is_hi_grp, i32 %s1_b_0, i32 %s1_a_0
  %mn1i_0  = select i1 %is_hi_grp, i32 %m1_b_0, i32 %m1_a_0

  %sc0f_0  = uitofp i32 %sc0i_0 to float
  %mn0f_0  = uitofp i32 %mn0i_0 to float
  %sc1f_0  = uitofp i32 %sc1i_0 to float
  %mn1f_0  = uitofp i32 %mn1i_0 to float
  %dd0_0   = fmul float %d_0, %sc0f_0
  %mm0_0   = fmul float %dmin_0, %mn0f_0
  %dd1_0   = fmul float %d_0, %sc1f_0
  %mm1_0   = fmul float %dmin_0, %mn1f_0

  ; Compute 4 low-nibble + 4 high-nibble dot products (factoring out dd0, mm0, dd1, mm1 -> only 2 scale FMAs!)
  %xl0_0 = extractelement <4 x float> %xlo_0, i32 0
  %xl1_0 = extractelement <4 x float> %xlo_0, i32 1
  %xl2_0 = extractelement <4 x float> %xlo_0, i32 2
  %xl3_0 = extractelement <4 x float> %xlo_0, i32 3
  %xh0_0 = extractelement <4 x float> %xhi_0, i32 0
  %xh1_0 = extractelement <4 x float> %xhi_0, i32 1
  %xh2_0 = extractelement <4 x float> %xhi_0, i32 2
  %xh3_0 = extractelement <4 x float> %xhi_0, i32 3

  %sxl01_0 = fadd float %xl0_0, %xl1_0
  %sxl23_0 = fadd float %xl2_0, %xl3_0
  %sxl_0   = fadd float %sxl01_0, %sxl23_0
  %sxh01_0 = fadd float %xh0_0, %xh1_0
  %sxh23_0 = fadd float %xh2_0, %xh3_0
  %sxh_0   = fadd float %sxh01_0, %sxh23_0

  ; Shift qhw right by qh_sh (= 2*grp) so bit 0 of each byte is lo-highbit, bit 1 is hi-highbit!
  %qhs_0 = lshr i32 %qhw_0, %qh_sh
  ; Byte 0
  %q0l_0 = and i32 %qsw_0, 15
  %h0l_0 = shl i32 %qhs_0, 4
  %h0lm_0 = and i32 %h0l_0, 16
  %v0l_0 = or i32 %q0l_0, %h0lm_0
  %f0l_0 = uitofp i32 %v0l_0 to float
  %dl0_0 = fmul float %f0l_0, %xl0_0

  %q0hr_0 = lshr i32 %qsw_0, 4
  %q0h_0 = and i32 %q0hr_0, 15
  %h0h_0 = shl i32 %qhs_0, 3
  %h0hm_0 = and i32 %h0h_0, 16
  %v0h_0 = or i32 %q0h_0, %h0hm_0
  %f0h_0 = uitofp i32 %v0h_0 to float
  %dh0_0 = fmul float %f0h_0, %xh0_0

  ; Byte 1
  %qsw1_0 = lshr i32 %qsw_0, 8
  %qhs1_0 = lshr i32 %qhs_0, 8
  %q1l_0 = and i32 %qsw1_0, 15
  %h1l_0 = shl i32 %qhs1_0, 4
  %h1lm_0 = and i32 %h1l_0, 16
  %v1l_0 = or i32 %q1l_0, %h1lm_0
  %f1l_0 = uitofp i32 %v1l_0 to float
  %dl1_0 = call float @llvm.fma.f32(float %f1l_0, float %xl1_0, float %dl0_0)

  %q1hr_0 = lshr i32 %qsw1_0, 4
  %q1h_0 = and i32 %q1hr_0, 15
  %h1h_0 = shl i32 %qhs1_0, 3
  %h1hm_0 = and i32 %h1h_0, 16
  %v1h_0 = or i32 %q1h_0, %h1hm_0
  %f1h_0 = uitofp i32 %v1h_0 to float
  %dh1_0 = call float @llvm.fma.f32(float %f1h_0, float %xh1_0, float %dh0_0)

  ; Byte 2
  %qsw2_0 = lshr i32 %qsw_0, 16
  %qhs2_0 = lshr i32 %qhs_0, 16
  %q2l_0 = and i32 %qsw2_0, 15
  %h2l_0 = shl i32 %qhs2_0, 4
  %h2lm_0 = and i32 %h2l_0, 16
  %v2l_0 = or i32 %q2l_0, %h2lm_0
  %f2l_0 = uitofp i32 %v2l_0 to float
  %dl2_0 = call float @llvm.fma.f32(float %f2l_0, float %xl2_0, float %dl1_0)

  %q2hr_0 = lshr i32 %qsw2_0, 4
  %q2h_0 = and i32 %q2hr_0, 15
  %h2h_0 = shl i32 %qhs2_0, 3
  %h2hm_0 = and i32 %h2h_0, 16
  %v2h_0 = or i32 %q2h_0, %h2hm_0
  %f2h_0 = uitofp i32 %v2h_0 to float
  %dh2_0 = call float @llvm.fma.f32(float %f2h_0, float %xh2_0, float %dh1_0)

  ; Byte 3
  %qsw3_0 = lshr i32 %qsw_0, 24
  %qhs3_0 = lshr i32 %qhs_0, 24
  %q3l_0 = and i32 %qsw3_0, 15
  %h3l_0 = shl i32 %qhs3_0, 4
  %h3lm_0 = and i32 %h3l_0, 16
  %v3l_0 = or i32 %q3l_0, %h3lm_0
  %f3l_0 = uitofp i32 %v3l_0 to float
  %dl3_0 = call float @llvm.fma.f32(float %f3l_0, float %xl3_0, float %dl2_0)

  %q3hr_0 = lshr i32 %qsw3_0, 4
  %q3h_0 = and i32 %q3hr_0, 15
  %h3h_0 = shl i32 %qhs3_0, 3
  %h3hm_0 = and i32 %h3h_0, 16
  %v3h_0 = or i32 %q3h_0, %h3hm_0
  %f3h_0 = uitofp i32 %v3h_0 to float
  %dh3_0 = call float @llvm.fma.f32(float %f3h_0, float %xh3_0, float %dh2_0)

  ; Combine dd0*dl3 - mm0*sxl + dd1*dh3 - mm1*sxh into acc!
  %neg_mm0_0 = fneg float %mm0_0
  %neg_mm1_0 = fneg float %mm1_0
  %t0_0 = call float @llvm.fma.f32(float %dd0_0, float %dl3_0, float %acc2)
  %t1_0 = call float @llvm.fma.f32(float %neg_mm0_0, float %sxl_0, float %t0_0)
  %t2_0 = call float @llvm.fma.f32(float %dd1_0, float %dh3_0, float %t1_0)
  %acc_m = call float @llvm.fma.f32(float %neg_mm1_0, float %sxh_0, float %t2_0)


  ; Block 1: wave-uniform header + 1x i32 qs load (128B/wave!) + 1x i32 qh load (32B!) + 2x <4 x float> x loads!
  %d_1    = call float @w4_load_f16(ptr addrspace(1) %blk1)
  %pdm_1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 2
  %dmin_1 = call float @w4_load_f16(ptr addrspace(1) %pdm_1)
  %psc0_1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 4
  %psc1_1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 8
  %psc2_1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 12
  %sw0_1  = load i32, ptr addrspace(1) %psc0_1, align 4
  %sw1_1  = load i32, ptr addrspace(1) %psc1_1, align 4
  %sw2_1  = load i32, ptr addrspace(1) %psc2_1, align 4

  %pqs_1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qs_bo64
  %qsw_1  = load i32, ptr addrspace(1) %pqs_1, align 4
  %pqh_1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qh_bo64
  %qhw_1  = load i32, ptr addrspace(1) %pqh_1, align 4

  %pxlo_1 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 0
  %pxhi_1 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 32
  %xlo_1  = load <4 x float>, ptr addrspace(1) %pxlo_1, align 16
  %xhi_1  = load <4 x float>, ptr addrspace(1) %pxhi_1, align 16

  ; Unpack ONLY this lane's 2 sub-block scales (is0=2*grp, is1=2*grp+1)!
  ; grp in {0,1}: s0=(sw0>>sc_sh)&63, s1=(sw0>>(sc_sh+8))&63; m0=(sw1>>sc_sh)&63, m1=(sw1>>(sc_sh+8))&63
  ; grp in {2,3}: a0=(sw2>>sc_sh)&15, a1=(sw2>>(sc_sh+8))&15, hi from sw0/sw1!
  %s0_lo_1 = lshr i32 %sw0_1, %sc_sh
  %s1_lo_1 = lshr i32 %s0_lo_1, 8
  %m0_lo_1 = lshr i32 %sw1_1, %sc_sh
  %m1_lo_1 = lshr i32 %m0_lo_1, 8

  %s0_a_1  = and i32 %s0_lo_1, 63
  %s1_a_1  = and i32 %s1_lo_1, 63
  %m0_a_1  = and i32 %m0_lo_1, 63
  %m1_a_1  = and i32 %m1_lo_1, 63

  %w2_s_1  = lshr i32 %sw2_1, %sc_sh
  %w2_n_1  = lshr i32 %w2_s_1, 8
  %b0l_1   = and i32 %w2_s_1, 15
  %b0h_1   = lshr i32 %w2_s_1, 4
  %b0hm_1  = and i32 %b0h_1, 15
  %b1l_1   = and i32 %w2_n_1, 15
  %b1h_1   = lshr i32 %w2_n_1, 4
  %b1hm_1  = and i32 %b1h_1, 15

  %s0_h2_1 = lshr i32 %s0_lo_1, 2
  %s0_hm_1 = and i32 %s0_h2_1, 48
  %s0_b_1  = or i32 %b0l_1, %s0_hm_1
  %m0_h2_1 = lshr i32 %m0_lo_1, 2
  %m0_hm_1 = and i32 %m0_h2_1, 48
  %m0_b_1  = or i32 %b0hm_1, %m0_hm_1

  %s1_h2_1 = lshr i32 %s1_lo_1, 2
  %s1_hm_1 = and i32 %s1_h2_1, 48
  %s1_b_1  = or i32 %b1l_1, %s1_hm_1
  %m1_h2_1 = lshr i32 %m1_lo_1, 2
  %m1_hm_1 = and i32 %m1_h2_1, 48
  %m1_b_1  = or i32 %b1hm_1, %m1_hm_1

  %sc0i_1  = select i1 %is_hi_grp, i32 %s0_b_1, i32 %s0_a_1
  %mn0i_1  = select i1 %is_hi_grp, i32 %m0_b_1, i32 %m0_a_1
  %sc1i_1  = select i1 %is_hi_grp, i32 %s1_b_1, i32 %s1_a_1
  %mn1i_1  = select i1 %is_hi_grp, i32 %m1_b_1, i32 %m1_a_1

  %sc0f_1  = uitofp i32 %sc0i_1 to float
  %mn0f_1  = uitofp i32 %mn0i_1 to float
  %sc1f_1  = uitofp i32 %sc1i_1 to float
  %mn1f_1  = uitofp i32 %mn1i_1 to float
  %dd0_1   = fmul float %d_1, %sc0f_1
  %mm0_1   = fmul float %dmin_1, %mn0f_1
  %dd1_1   = fmul float %d_1, %sc1f_1
  %mm1_1   = fmul float %dmin_1, %mn1f_1

  ; Compute 4 low-nibble + 4 high-nibble dot products (factoring out dd0, mm0, dd1, mm1 -> only 2 scale FMAs!)
  %xl0_1 = extractelement <4 x float> %xlo_1, i32 0
  %xl1_1 = extractelement <4 x float> %xlo_1, i32 1
  %xl2_1 = extractelement <4 x float> %xlo_1, i32 2
  %xl3_1 = extractelement <4 x float> %xlo_1, i32 3
  %xh0_1 = extractelement <4 x float> %xhi_1, i32 0
  %xh1_1 = extractelement <4 x float> %xhi_1, i32 1
  %xh2_1 = extractelement <4 x float> %xhi_1, i32 2
  %xh3_1 = extractelement <4 x float> %xhi_1, i32 3

  %sxl01_1 = fadd float %xl0_1, %xl1_1
  %sxl23_1 = fadd float %xl2_1, %xl3_1
  %sxl_1   = fadd float %sxl01_1, %sxl23_1
  %sxh01_1 = fadd float %xh0_1, %xh1_1
  %sxh23_1 = fadd float %xh2_1, %xh3_1
  %sxh_1   = fadd float %sxh01_1, %sxh23_1

  ; Shift qhw right by qh_sh (= 2*grp) so bit 0 of each byte is lo-highbit, bit 1 is hi-highbit!
  %qhs_1 = lshr i32 %qhw_1, %qh_sh
  ; Byte 0
  %q0l_1 = and i32 %qsw_1, 15
  %h0l_1 = shl i32 %qhs_1, 4
  %h0lm_1 = and i32 %h0l_1, 16
  %v0l_1 = or i32 %q0l_1, %h0lm_1
  %f0l_1 = uitofp i32 %v0l_1 to float
  %dl0_1 = fmul float %f0l_1, %xl0_1

  %q0hr_1 = lshr i32 %qsw_1, 4
  %q0h_1 = and i32 %q0hr_1, 15
  %h0h_1 = shl i32 %qhs_1, 3
  %h0hm_1 = and i32 %h0h_1, 16
  %v0h_1 = or i32 %q0h_1, %h0hm_1
  %f0h_1 = uitofp i32 %v0h_1 to float
  %dh0_1 = fmul float %f0h_1, %xh0_1

  ; Byte 1
  %qsw1_1 = lshr i32 %qsw_1, 8
  %qhs1_1 = lshr i32 %qhs_1, 8
  %q1l_1 = and i32 %qsw1_1, 15
  %h1l_1 = shl i32 %qhs1_1, 4
  %h1lm_1 = and i32 %h1l_1, 16
  %v1l_1 = or i32 %q1l_1, %h1lm_1
  %f1l_1 = uitofp i32 %v1l_1 to float
  %dl1_1 = call float @llvm.fma.f32(float %f1l_1, float %xl1_1, float %dl0_1)

  %q1hr_1 = lshr i32 %qsw1_1, 4
  %q1h_1 = and i32 %q1hr_1, 15
  %h1h_1 = shl i32 %qhs1_1, 3
  %h1hm_1 = and i32 %h1h_1, 16
  %v1h_1 = or i32 %q1h_1, %h1hm_1
  %f1h_1 = uitofp i32 %v1h_1 to float
  %dh1_1 = call float @llvm.fma.f32(float %f1h_1, float %xh1_1, float %dh0_1)

  ; Byte 2
  %qsw2_1 = lshr i32 %qsw_1, 16
  %qhs2_1 = lshr i32 %qhs_1, 16
  %q2l_1 = and i32 %qsw2_1, 15
  %h2l_1 = shl i32 %qhs2_1, 4
  %h2lm_1 = and i32 %h2l_1, 16
  %v2l_1 = or i32 %q2l_1, %h2lm_1
  %f2l_1 = uitofp i32 %v2l_1 to float
  %dl2_1 = call float @llvm.fma.f32(float %f2l_1, float %xl2_1, float %dl1_1)

  %q2hr_1 = lshr i32 %qsw2_1, 4
  %q2h_1 = and i32 %q2hr_1, 15
  %h2h_1 = shl i32 %qhs2_1, 3
  %h2hm_1 = and i32 %h2h_1, 16
  %v2h_1 = or i32 %q2h_1, %h2hm_1
  %f2h_1 = uitofp i32 %v2h_1 to float
  %dh2_1 = call float @llvm.fma.f32(float %f2h_1, float %xh2_1, float %dh1_1)

  ; Byte 3
  %qsw3_1 = lshr i32 %qsw_1, 24
  %qhs3_1 = lshr i32 %qhs_1, 24
  %q3l_1 = and i32 %qsw3_1, 15
  %h3l_1 = shl i32 %qhs3_1, 4
  %h3lm_1 = and i32 %h3l_1, 16
  %v3l_1 = or i32 %q3l_1, %h3lm_1
  %f3l_1 = uitofp i32 %v3l_1 to float
  %dl3_1 = call float @llvm.fma.f32(float %f3l_1, float %xl3_1, float %dl2_1)

  %q3hr_1 = lshr i32 %qsw3_1, 4
  %q3h_1 = and i32 %q3hr_1, 15
  %h3h_1 = shl i32 %qhs3_1, 3
  %h3hm_1 = and i32 %h3h_1, 16
  %v3h_1 = or i32 %q3h_1, %h3hm_1
  %f3h_1 = uitofp i32 %v3h_1 to float
  %dh3_1 = call float @llvm.fma.f32(float %f3h_1, float %xh3_1, float %dh2_1)

  ; Combine dd0*dl3 - mm0*sxl + dd1*dh3 - mm1*sxh into acc!
  %neg_mm0_1 = fneg float %mm0_1
  %neg_mm1_1 = fneg float %mm1_1
  %t0_1 = call float @llvm.fma.f32(float %dd0_1, float %dl3_1, float %acc_m)
  %t1_1 = call float @llvm.fma.f32(float %neg_mm0_1, float %sxl_1, float %t0_1)
  %t2_1 = call float @llvm.fma.f32(float %dd1_1, float %dh3_1, float %t1_1)
  %acc2_n = call float @llvm.fma.f32(float %neg_mm1_1, float %sxh_1, float %t2_1)

  %bi2_n = add i32 %bi2, 2
  %m2    = icmp ult i32 %bi2_n, %nb_even
  br i1 %m2, label %loop2, label %chk_tail

chk_tail:
  %acc_t = phi float [ 0.0, %prep ], [ %acc2_n, %loop2 ]
  %has_t = icmp ult i32 %nb_even, %nb
  br i1 %has_t, label %tail, label %reduce

tail:
  %bt64  = zext i32 %nb_even to i64
  %bot   = mul i64 %bt64, 176
  %blkt  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %kbt   = shl i64 %bt64, 8
  %kot   = add i64 %kbt, %x_l_off64
  %pxt   = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %kot

  ; Block t: wave-uniform header + 1x i32 qs load (128B/wave!) + 1x i32 qh load (32B!) + 2x <4 x float> x loads!
  %d_t    = call float @w4_load_f16(ptr addrspace(1) %blkt)
  %pdm_t  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 2
  %dmin_t = call float @w4_load_f16(ptr addrspace(1) %pdm_t)
  %psc0_t = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 4
  %psc1_t = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 8
  %psc2_t = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 12
  %sw0_t  = load i32, ptr addrspace(1) %psc0_t, align 4
  %sw1_t  = load i32, ptr addrspace(1) %psc1_t, align 4
  %sw2_t  = load i32, ptr addrspace(1) %psc2_t, align 4

  %pqs_t  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qs_bo64
  %qsw_t  = load i32, ptr addrspace(1) %pqs_t, align 4
  %pqh_t  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qh_bo64
  %qhw_t  = load i32, ptr addrspace(1) %pqh_t, align 4

  %pxlo_t = getelementptr inbounds float, ptr addrspace(1) %pxt, i64 0
  %pxhi_t = getelementptr inbounds float, ptr addrspace(1) %pxt, i64 32
  %xlo_t  = load <4 x float>, ptr addrspace(1) %pxlo_t, align 16
  %xhi_t  = load <4 x float>, ptr addrspace(1) %pxhi_t, align 16

  ; Unpack ONLY this lane's 2 sub-block scales (is0=2*grp, is1=2*grp+1)!
  ; grp in {0,1}: s0=(sw0>>sc_sh)&63, s1=(sw0>>(sc_sh+8))&63; m0=(sw1>>sc_sh)&63, m1=(sw1>>(sc_sh+8))&63
  ; grp in {2,3}: a0=(sw2>>sc_sh)&15, a1=(sw2>>(sc_sh+8))&15, hi from sw0/sw1!
  %s0_lo_t = lshr i32 %sw0_t, %sc_sh
  %s1_lo_t = lshr i32 %s0_lo_t, 8
  %m0_lo_t = lshr i32 %sw1_t, %sc_sh
  %m1_lo_t = lshr i32 %m0_lo_t, 8

  %s0_a_t  = and i32 %s0_lo_t, 63
  %s1_a_t  = and i32 %s1_lo_t, 63
  %m0_a_t  = and i32 %m0_lo_t, 63
  %m1_a_t  = and i32 %m1_lo_t, 63

  %w2_s_t  = lshr i32 %sw2_t, %sc_sh
  %w2_n_t  = lshr i32 %w2_s_t, 8
  %b0l_t   = and i32 %w2_s_t, 15
  %b0h_t   = lshr i32 %w2_s_t, 4
  %b0hm_t  = and i32 %b0h_t, 15
  %b1l_t   = and i32 %w2_n_t, 15
  %b1h_t   = lshr i32 %w2_n_t, 4
  %b1hm_t  = and i32 %b1h_t, 15

  %s0_h2_t = lshr i32 %s0_lo_t, 2
  %s0_hm_t = and i32 %s0_h2_t, 48
  %s0_b_t  = or i32 %b0l_t, %s0_hm_t
  %m0_h2_t = lshr i32 %m0_lo_t, 2
  %m0_hm_t = and i32 %m0_h2_t, 48
  %m0_b_t  = or i32 %b0hm_t, %m0_hm_t

  %s1_h2_t = lshr i32 %s1_lo_t, 2
  %s1_hm_t = and i32 %s1_h2_t, 48
  %s1_b_t  = or i32 %b1l_t, %s1_hm_t
  %m1_h2_t = lshr i32 %m1_lo_t, 2
  %m1_hm_t = and i32 %m1_h2_t, 48
  %m1_b_t  = or i32 %b1hm_t, %m1_hm_t

  %sc0i_t  = select i1 %is_hi_grp, i32 %s0_b_t, i32 %s0_a_t
  %mn0i_t  = select i1 %is_hi_grp, i32 %m0_b_t, i32 %m0_a_t
  %sc1i_t  = select i1 %is_hi_grp, i32 %s1_b_t, i32 %s1_a_t
  %mn1i_t  = select i1 %is_hi_grp, i32 %m1_b_t, i32 %m1_a_t

  %sc0f_t  = uitofp i32 %sc0i_t to float
  %mn0f_t  = uitofp i32 %mn0i_t to float
  %sc1f_t  = uitofp i32 %sc1i_t to float
  %mn1f_t  = uitofp i32 %mn1i_t to float
  %dd0_t   = fmul float %d_t, %sc0f_t
  %mm0_t   = fmul float %dmin_t, %mn0f_t
  %dd1_t   = fmul float %d_t, %sc1f_t
  %mm1_t   = fmul float %dmin_t, %mn1f_t

  ; Compute 4 low-nibble + 4 high-nibble dot products (factoring out dd0, mm0, dd1, mm1 -> only 2 scale FMAs!)
  %xl0_t = extractelement <4 x float> %xlo_t, i32 0
  %xl1_t = extractelement <4 x float> %xlo_t, i32 1
  %xl2_t = extractelement <4 x float> %xlo_t, i32 2
  %xl3_t = extractelement <4 x float> %xlo_t, i32 3
  %xh0_t = extractelement <4 x float> %xhi_t, i32 0
  %xh1_t = extractelement <4 x float> %xhi_t, i32 1
  %xh2_t = extractelement <4 x float> %xhi_t, i32 2
  %xh3_t = extractelement <4 x float> %xhi_t, i32 3

  %sxl01_t = fadd float %xl0_t, %xl1_t
  %sxl23_t = fadd float %xl2_t, %xl3_t
  %sxl_t   = fadd float %sxl01_t, %sxl23_t
  %sxh01_t = fadd float %xh0_t, %xh1_t
  %sxh23_t = fadd float %xh2_t, %xh3_t
  %sxh_t   = fadd float %sxh01_t, %sxh23_t

  ; Shift qhw right by qh_sh (= 2*grp) so bit 0 of each byte is lo-highbit, bit 1 is hi-highbit!
  %qhs_t = lshr i32 %qhw_t, %qh_sh
  ; Byte 0
  %q0l_t = and i32 %qsw_t, 15
  %h0l_t = shl i32 %qhs_t, 4
  %h0lm_t = and i32 %h0l_t, 16
  %v0l_t = or i32 %q0l_t, %h0lm_t
  %f0l_t = uitofp i32 %v0l_t to float
  %dl0_t = fmul float %f0l_t, %xl0_t

  %q0hr_t = lshr i32 %qsw_t, 4
  %q0h_t = and i32 %q0hr_t, 15
  %h0h_t = shl i32 %qhs_t, 3
  %h0hm_t = and i32 %h0h_t, 16
  %v0h_t = or i32 %q0h_t, %h0hm_t
  %f0h_t = uitofp i32 %v0h_t to float
  %dh0_t = fmul float %f0h_t, %xh0_t

  ; Byte 1
  %qsw1_t = lshr i32 %qsw_t, 8
  %qhs1_t = lshr i32 %qhs_t, 8
  %q1l_t = and i32 %qsw1_t, 15
  %h1l_t = shl i32 %qhs1_t, 4
  %h1lm_t = and i32 %h1l_t, 16
  %v1l_t = or i32 %q1l_t, %h1lm_t
  %f1l_t = uitofp i32 %v1l_t to float
  %dl1_t = call float @llvm.fma.f32(float %f1l_t, float %xl1_t, float %dl0_t)

  %q1hr_t = lshr i32 %qsw1_t, 4
  %q1h_t = and i32 %q1hr_t, 15
  %h1h_t = shl i32 %qhs1_t, 3
  %h1hm_t = and i32 %h1h_t, 16
  %v1h_t = or i32 %q1h_t, %h1hm_t
  %f1h_t = uitofp i32 %v1h_t to float
  %dh1_t = call float @llvm.fma.f32(float %f1h_t, float %xh1_t, float %dh0_t)

  ; Byte 2
  %qsw2_t = lshr i32 %qsw_t, 16
  %qhs2_t = lshr i32 %qhs_t, 16
  %q2l_t = and i32 %qsw2_t, 15
  %h2l_t = shl i32 %qhs2_t, 4
  %h2lm_t = and i32 %h2l_t, 16
  %v2l_t = or i32 %q2l_t, %h2lm_t
  %f2l_t = uitofp i32 %v2l_t to float
  %dl2_t = call float @llvm.fma.f32(float %f2l_t, float %xl2_t, float %dl1_t)

  %q2hr_t = lshr i32 %qsw2_t, 4
  %q2h_t = and i32 %q2hr_t, 15
  %h2h_t = shl i32 %qhs2_t, 3
  %h2hm_t = and i32 %h2h_t, 16
  %v2h_t = or i32 %q2h_t, %h2hm_t
  %f2h_t = uitofp i32 %v2h_t to float
  %dh2_t = call float @llvm.fma.f32(float %f2h_t, float %xh2_t, float %dh1_t)

  ; Byte 3
  %qsw3_t = lshr i32 %qsw_t, 24
  %qhs3_t = lshr i32 %qhs_t, 24
  %q3l_t = and i32 %qsw3_t, 15
  %h3l_t = shl i32 %qhs3_t, 4
  %h3lm_t = and i32 %h3l_t, 16
  %v3l_t = or i32 %q3l_t, %h3lm_t
  %f3l_t = uitofp i32 %v3l_t to float
  %dl3_t = call float @llvm.fma.f32(float %f3l_t, float %xl3_t, float %dl2_t)

  %q3hr_t = lshr i32 %qsw3_t, 4
  %q3h_t = and i32 %q3hr_t, 15
  %h3h_t = shl i32 %qhs3_t, 3
  %h3hm_t = and i32 %h3h_t, 16
  %v3h_t = or i32 %q3h_t, %h3hm_t
  %f3h_t = uitofp i32 %v3h_t to float
  %dh3_t = call float @llvm.fma.f32(float %f3h_t, float %xh3_t, float %dh2_t)

  ; Combine dd0*dl3 - mm0*sxl + dd1*dh3 - mm1*sxh into acc!
  %neg_mm0_t = fneg float %mm0_t
  %neg_mm1_t = fneg float %mm1_t
  %t0_t = call float @llvm.fma.f32(float %dd0_t, float %dl3_t, float %acc_t)
  %t1_t = call float @llvm.fma.f32(float %neg_mm0_t, float %sxl_t, float %t0_t)
  %t2_t = call float @llvm.fma.f32(float %dd1_t, float %dh3_t, float %t1_t)
  %acc_tf = call float @llvm.fma.f32(float %neg_mm1_t, float %sxh_t, float %t2_t)

  br label %reduce

reduce:
  %acc_fin = phi float [ %acc_t, %chk_tail ], [ %acc_tf, %tail ]
  %sum = call float @w4_wave32_sum(float %acc_fin)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:

  %sc  = fmul float %sum, %scale
  %py  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y_idx
  %da  = icmp ne i32 %add_flag, 0
  br i1 %da, label %st_add, label %st_set

st_add:
  %old = load float, ptr addrspace(1) %py, align 4
  %nw  = fadd float %old, %sc
  store float %nw, ptr addrspace(1) %py, align 4
  br label %exit

st_set:
  store float %sc, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_gemv_q5k_grp_v2_w32 — Vectorized 8x4 Q5_K GEMV (1x i32 qs + 1x i32 qh + 2x vec4 x, 2x unroll!)
; ============================================================================
define amdgpu_kernel void @ds41_gemv_q5k_grp_v2_w32(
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
  %grow = add i32 %row0, %wave
  %Mtot = mul i32 %G, %M_grp
  %ok   = icmp ult i32 %grow, %Mtot
  br i1 %ok, label %prep, label %exit

prep:
  %grp    = udiv i32 %grow, %M_grp
  %nb     = lshr i32 %K_grp, 8
  %nb64   = zext i32 %nb to i64
  %Kg64   = zext i32 %K_grp to i64
  %grow64 = zext i32 %grow to i64
  %grp64  = zext i32 %grp to i64
  %row_b  = mul i64 %nb64, 176
  %w_off  = mul i64 %grow64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x_off  = mul i64 %grp64, %Kg64
  %x_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x_off
  %y_idx  = add i64 %grow64, 0
  ; Lane mapping: sg = lane >> 3 (0..3), l4 = lane & 7 (0..7 -> 4 elems each!)
  %sg     = lshr i32 %lane, 3
  %l4     = and i32 %lane, 7
  %lane4  = shl i32 %lane, 2
  %qs_bo  = add i32 48, %lane4
  %l4_4_tmp = shl i32 %l4, 2
  %qh_bo  = add i32 16, %l4_4_tmp
  %qs_bo64 = zext i32 %qs_bo to i64
  %qh_bo64 = zext i32 %qh_bo to i64
  %sg_lo   = and i32 %sg, 1
  %sc_sh   = shl i32 %sg_lo, 4
  %is_hi_grp = icmp uge i32 %sg, 2
  %qh_sh   = shl i32 %sg, 1
  %sg64k   = shl i32 %sg, 6
  %x_l_off = add i32 %sg64k, %l4_4_tmp
  %x_l_off64 = zext i32 %x_l_off to i64
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_tail

loop2:
  %bi2  = phi i32 [ 0, %prep ], [ %bi2_n, %loop2 ]
  %acc2 = phi float [ 0.0, %prep ], [ %acc2_n, %loop2 ]
  %bi2_64 = zext i32 %bi2 to i64
  %bo0    = mul i64 %bi2_64, 176
  %blk0   = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bo0
  %blk1   = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 176
  %kb0    = shl i64 %bi2_64, 8
  %ko0    = add i64 %kb0, %x_l_off64
  %px0    = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %ko0
  %px1    = getelementptr inbounds float, ptr addrspace(1) %px0, i64 256

  ; Block 0: wave-uniform header + 1x i32 qs load (128B/wave!) + 1x i32 qh load (32B!) + 2x <4 x float> x loads!
  %d_0    = call float @w4_load_f16(ptr addrspace(1) %blk0)
  %pdm_0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 2
  %dmin_0 = call float @w4_load_f16(ptr addrspace(1) %pdm_0)
  %psc0_0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 4
  %psc1_0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 8
  %psc2_0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 12
  %sw0_0  = load i32, ptr addrspace(1) %psc0_0, align 4
  %sw1_0  = load i32, ptr addrspace(1) %psc1_0, align 4
  %sw2_0  = load i32, ptr addrspace(1) %psc2_0, align 4

  %pqs_0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qs_bo64
  %qsw_0  = load i32, ptr addrspace(1) %pqs_0, align 4
  %pqh_0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qh_bo64
  %qhw_0  = load i32, ptr addrspace(1) %pqh_0, align 4

  %pxlo_0 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 0
  %pxhi_0 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 32
  %xlo_0  = load <4 x float>, ptr addrspace(1) %pxlo_0, align 16
  %xhi_0  = load <4 x float>, ptr addrspace(1) %pxhi_0, align 16

  ; Unpack ONLY this lane's 2 sub-block scales (is0=2*grp, is1=2*grp+1)!
  ; grp in {0,1}: s0=(sw0>>sc_sh)&63, s1=(sw0>>(sc_sh+8))&63; m0=(sw1>>sc_sh)&63, m1=(sw1>>(sc_sh+8))&63
  ; grp in {2,3}: a0=(sw2>>sc_sh)&15, a1=(sw2>>(sc_sh+8))&15, hi from sw0/sw1!
  %s0_lo_0 = lshr i32 %sw0_0, %sc_sh
  %s1_lo_0 = lshr i32 %s0_lo_0, 8
  %m0_lo_0 = lshr i32 %sw1_0, %sc_sh
  %m1_lo_0 = lshr i32 %m0_lo_0, 8

  %s0_a_0  = and i32 %s0_lo_0, 63
  %s1_a_0  = and i32 %s1_lo_0, 63
  %m0_a_0  = and i32 %m0_lo_0, 63
  %m1_a_0  = and i32 %m1_lo_0, 63

  %w2_s_0  = lshr i32 %sw2_0, %sc_sh
  %w2_n_0  = lshr i32 %w2_s_0, 8
  %b0l_0   = and i32 %w2_s_0, 15
  %b0h_0   = lshr i32 %w2_s_0, 4
  %b0hm_0  = and i32 %b0h_0, 15
  %b1l_0   = and i32 %w2_n_0, 15
  %b1h_0   = lshr i32 %w2_n_0, 4
  %b1hm_0  = and i32 %b1h_0, 15

  %s0_h2_0 = lshr i32 %s0_lo_0, 2
  %s0_hm_0 = and i32 %s0_h2_0, 48
  %s0_b_0  = or i32 %b0l_0, %s0_hm_0
  %m0_h2_0 = lshr i32 %m0_lo_0, 2
  %m0_hm_0 = and i32 %m0_h2_0, 48
  %m0_b_0  = or i32 %b0hm_0, %m0_hm_0

  %s1_h2_0 = lshr i32 %s1_lo_0, 2
  %s1_hm_0 = and i32 %s1_h2_0, 48
  %s1_b_0  = or i32 %b1l_0, %s1_hm_0
  %m1_h2_0 = lshr i32 %m1_lo_0, 2
  %m1_hm_0 = and i32 %m1_h2_0, 48
  %m1_b_0  = or i32 %b1hm_0, %m1_hm_0

  %sc0i_0  = select i1 %is_hi_grp, i32 %s0_b_0, i32 %s0_a_0
  %mn0i_0  = select i1 %is_hi_grp, i32 %m0_b_0, i32 %m0_a_0
  %sc1i_0  = select i1 %is_hi_grp, i32 %s1_b_0, i32 %s1_a_0
  %mn1i_0  = select i1 %is_hi_grp, i32 %m1_b_0, i32 %m1_a_0

  %sc0f_0  = uitofp i32 %sc0i_0 to float
  %mn0f_0  = uitofp i32 %mn0i_0 to float
  %sc1f_0  = uitofp i32 %sc1i_0 to float
  %mn1f_0  = uitofp i32 %mn1i_0 to float
  %dd0_0   = fmul float %d_0, %sc0f_0
  %mm0_0   = fmul float %dmin_0, %mn0f_0
  %dd1_0   = fmul float %d_0, %sc1f_0
  %mm1_0   = fmul float %dmin_0, %mn1f_0

  ; Compute 4 low-nibble + 4 high-nibble dot products (factoring out dd0, mm0, dd1, mm1 -> only 2 scale FMAs!)
  %xl0_0 = extractelement <4 x float> %xlo_0, i32 0
  %xl1_0 = extractelement <4 x float> %xlo_0, i32 1
  %xl2_0 = extractelement <4 x float> %xlo_0, i32 2
  %xl3_0 = extractelement <4 x float> %xlo_0, i32 3
  %xh0_0 = extractelement <4 x float> %xhi_0, i32 0
  %xh1_0 = extractelement <4 x float> %xhi_0, i32 1
  %xh2_0 = extractelement <4 x float> %xhi_0, i32 2
  %xh3_0 = extractelement <4 x float> %xhi_0, i32 3

  %sxl01_0 = fadd float %xl0_0, %xl1_0
  %sxl23_0 = fadd float %xl2_0, %xl3_0
  %sxl_0   = fadd float %sxl01_0, %sxl23_0
  %sxh01_0 = fadd float %xh0_0, %xh1_0
  %sxh23_0 = fadd float %xh2_0, %xh3_0
  %sxh_0   = fadd float %sxh01_0, %sxh23_0

  ; Shift qhw right by qh_sh (= 2*grp) so bit 0 of each byte is lo-highbit, bit 1 is hi-highbit!
  %qhs_0 = lshr i32 %qhw_0, %qh_sh
  ; Byte 0
  %q0l_0 = and i32 %qsw_0, 15
  %h0l_0 = shl i32 %qhs_0, 4
  %h0lm_0 = and i32 %h0l_0, 16
  %v0l_0 = or i32 %q0l_0, %h0lm_0
  %f0l_0 = uitofp i32 %v0l_0 to float
  %dl0_0 = fmul float %f0l_0, %xl0_0

  %q0hr_0 = lshr i32 %qsw_0, 4
  %q0h_0 = and i32 %q0hr_0, 15
  %h0h_0 = shl i32 %qhs_0, 3
  %h0hm_0 = and i32 %h0h_0, 16
  %v0h_0 = or i32 %q0h_0, %h0hm_0
  %f0h_0 = uitofp i32 %v0h_0 to float
  %dh0_0 = fmul float %f0h_0, %xh0_0

  ; Byte 1
  %qsw1_0 = lshr i32 %qsw_0, 8
  %qhs1_0 = lshr i32 %qhs_0, 8
  %q1l_0 = and i32 %qsw1_0, 15
  %h1l_0 = shl i32 %qhs1_0, 4
  %h1lm_0 = and i32 %h1l_0, 16
  %v1l_0 = or i32 %q1l_0, %h1lm_0
  %f1l_0 = uitofp i32 %v1l_0 to float
  %dl1_0 = call float @llvm.fma.f32(float %f1l_0, float %xl1_0, float %dl0_0)

  %q1hr_0 = lshr i32 %qsw1_0, 4
  %q1h_0 = and i32 %q1hr_0, 15
  %h1h_0 = shl i32 %qhs1_0, 3
  %h1hm_0 = and i32 %h1h_0, 16
  %v1h_0 = or i32 %q1h_0, %h1hm_0
  %f1h_0 = uitofp i32 %v1h_0 to float
  %dh1_0 = call float @llvm.fma.f32(float %f1h_0, float %xh1_0, float %dh0_0)

  ; Byte 2
  %qsw2_0 = lshr i32 %qsw_0, 16
  %qhs2_0 = lshr i32 %qhs_0, 16
  %q2l_0 = and i32 %qsw2_0, 15
  %h2l_0 = shl i32 %qhs2_0, 4
  %h2lm_0 = and i32 %h2l_0, 16
  %v2l_0 = or i32 %q2l_0, %h2lm_0
  %f2l_0 = uitofp i32 %v2l_0 to float
  %dl2_0 = call float @llvm.fma.f32(float %f2l_0, float %xl2_0, float %dl1_0)

  %q2hr_0 = lshr i32 %qsw2_0, 4
  %q2h_0 = and i32 %q2hr_0, 15
  %h2h_0 = shl i32 %qhs2_0, 3
  %h2hm_0 = and i32 %h2h_0, 16
  %v2h_0 = or i32 %q2h_0, %h2hm_0
  %f2h_0 = uitofp i32 %v2h_0 to float
  %dh2_0 = call float @llvm.fma.f32(float %f2h_0, float %xh2_0, float %dh1_0)

  ; Byte 3
  %qsw3_0 = lshr i32 %qsw_0, 24
  %qhs3_0 = lshr i32 %qhs_0, 24
  %q3l_0 = and i32 %qsw3_0, 15
  %h3l_0 = shl i32 %qhs3_0, 4
  %h3lm_0 = and i32 %h3l_0, 16
  %v3l_0 = or i32 %q3l_0, %h3lm_0
  %f3l_0 = uitofp i32 %v3l_0 to float
  %dl3_0 = call float @llvm.fma.f32(float %f3l_0, float %xl3_0, float %dl2_0)

  %q3hr_0 = lshr i32 %qsw3_0, 4
  %q3h_0 = and i32 %q3hr_0, 15
  %h3h_0 = shl i32 %qhs3_0, 3
  %h3hm_0 = and i32 %h3h_0, 16
  %v3h_0 = or i32 %q3h_0, %h3hm_0
  %f3h_0 = uitofp i32 %v3h_0 to float
  %dh3_0 = call float @llvm.fma.f32(float %f3h_0, float %xh3_0, float %dh2_0)

  ; Combine dd0*dl3 - mm0*sxl + dd1*dh3 - mm1*sxh into acc!
  %neg_mm0_0 = fneg float %mm0_0
  %neg_mm1_0 = fneg float %mm1_0
  %t0_0 = call float @llvm.fma.f32(float %dd0_0, float %dl3_0, float %acc2)
  %t1_0 = call float @llvm.fma.f32(float %neg_mm0_0, float %sxl_0, float %t0_0)
  %t2_0 = call float @llvm.fma.f32(float %dd1_0, float %dh3_0, float %t1_0)
  %acc_m = call float @llvm.fma.f32(float %neg_mm1_0, float %sxh_0, float %t2_0)


  ; Block 1: wave-uniform header + 1x i32 qs load (128B/wave!) + 1x i32 qh load (32B!) + 2x <4 x float> x loads!
  %d_1    = call float @w4_load_f16(ptr addrspace(1) %blk1)
  %pdm_1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 2
  %dmin_1 = call float @w4_load_f16(ptr addrspace(1) %pdm_1)
  %psc0_1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 4
  %psc1_1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 8
  %psc2_1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 12
  %sw0_1  = load i32, ptr addrspace(1) %psc0_1, align 4
  %sw1_1  = load i32, ptr addrspace(1) %psc1_1, align 4
  %sw2_1  = load i32, ptr addrspace(1) %psc2_1, align 4

  %pqs_1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qs_bo64
  %qsw_1  = load i32, ptr addrspace(1) %pqs_1, align 4
  %pqh_1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qh_bo64
  %qhw_1  = load i32, ptr addrspace(1) %pqh_1, align 4

  %pxlo_1 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 0
  %pxhi_1 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 32
  %xlo_1  = load <4 x float>, ptr addrspace(1) %pxlo_1, align 16
  %xhi_1  = load <4 x float>, ptr addrspace(1) %pxhi_1, align 16

  ; Unpack ONLY this lane's 2 sub-block scales (is0=2*grp, is1=2*grp+1)!
  ; grp in {0,1}: s0=(sw0>>sc_sh)&63, s1=(sw0>>(sc_sh+8))&63; m0=(sw1>>sc_sh)&63, m1=(sw1>>(sc_sh+8))&63
  ; grp in {2,3}: a0=(sw2>>sc_sh)&15, a1=(sw2>>(sc_sh+8))&15, hi from sw0/sw1!
  %s0_lo_1 = lshr i32 %sw0_1, %sc_sh
  %s1_lo_1 = lshr i32 %s0_lo_1, 8
  %m0_lo_1 = lshr i32 %sw1_1, %sc_sh
  %m1_lo_1 = lshr i32 %m0_lo_1, 8

  %s0_a_1  = and i32 %s0_lo_1, 63
  %s1_a_1  = and i32 %s1_lo_1, 63
  %m0_a_1  = and i32 %m0_lo_1, 63
  %m1_a_1  = and i32 %m1_lo_1, 63

  %w2_s_1  = lshr i32 %sw2_1, %sc_sh
  %w2_n_1  = lshr i32 %w2_s_1, 8
  %b0l_1   = and i32 %w2_s_1, 15
  %b0h_1   = lshr i32 %w2_s_1, 4
  %b0hm_1  = and i32 %b0h_1, 15
  %b1l_1   = and i32 %w2_n_1, 15
  %b1h_1   = lshr i32 %w2_n_1, 4
  %b1hm_1  = and i32 %b1h_1, 15

  %s0_h2_1 = lshr i32 %s0_lo_1, 2
  %s0_hm_1 = and i32 %s0_h2_1, 48
  %s0_b_1  = or i32 %b0l_1, %s0_hm_1
  %m0_h2_1 = lshr i32 %m0_lo_1, 2
  %m0_hm_1 = and i32 %m0_h2_1, 48
  %m0_b_1  = or i32 %b0hm_1, %m0_hm_1

  %s1_h2_1 = lshr i32 %s1_lo_1, 2
  %s1_hm_1 = and i32 %s1_h2_1, 48
  %s1_b_1  = or i32 %b1l_1, %s1_hm_1
  %m1_h2_1 = lshr i32 %m1_lo_1, 2
  %m1_hm_1 = and i32 %m1_h2_1, 48
  %m1_b_1  = or i32 %b1hm_1, %m1_hm_1

  %sc0i_1  = select i1 %is_hi_grp, i32 %s0_b_1, i32 %s0_a_1
  %mn0i_1  = select i1 %is_hi_grp, i32 %m0_b_1, i32 %m0_a_1
  %sc1i_1  = select i1 %is_hi_grp, i32 %s1_b_1, i32 %s1_a_1
  %mn1i_1  = select i1 %is_hi_grp, i32 %m1_b_1, i32 %m1_a_1

  %sc0f_1  = uitofp i32 %sc0i_1 to float
  %mn0f_1  = uitofp i32 %mn0i_1 to float
  %sc1f_1  = uitofp i32 %sc1i_1 to float
  %mn1f_1  = uitofp i32 %mn1i_1 to float
  %dd0_1   = fmul float %d_1, %sc0f_1
  %mm0_1   = fmul float %dmin_1, %mn0f_1
  %dd1_1   = fmul float %d_1, %sc1f_1
  %mm1_1   = fmul float %dmin_1, %mn1f_1

  ; Compute 4 low-nibble + 4 high-nibble dot products (factoring out dd0, mm0, dd1, mm1 -> only 2 scale FMAs!)
  %xl0_1 = extractelement <4 x float> %xlo_1, i32 0
  %xl1_1 = extractelement <4 x float> %xlo_1, i32 1
  %xl2_1 = extractelement <4 x float> %xlo_1, i32 2
  %xl3_1 = extractelement <4 x float> %xlo_1, i32 3
  %xh0_1 = extractelement <4 x float> %xhi_1, i32 0
  %xh1_1 = extractelement <4 x float> %xhi_1, i32 1
  %xh2_1 = extractelement <4 x float> %xhi_1, i32 2
  %xh3_1 = extractelement <4 x float> %xhi_1, i32 3

  %sxl01_1 = fadd float %xl0_1, %xl1_1
  %sxl23_1 = fadd float %xl2_1, %xl3_1
  %sxl_1   = fadd float %sxl01_1, %sxl23_1
  %sxh01_1 = fadd float %xh0_1, %xh1_1
  %sxh23_1 = fadd float %xh2_1, %xh3_1
  %sxh_1   = fadd float %sxh01_1, %sxh23_1

  ; Shift qhw right by qh_sh (= 2*grp) so bit 0 of each byte is lo-highbit, bit 1 is hi-highbit!
  %qhs_1 = lshr i32 %qhw_1, %qh_sh
  ; Byte 0
  %q0l_1 = and i32 %qsw_1, 15
  %h0l_1 = shl i32 %qhs_1, 4
  %h0lm_1 = and i32 %h0l_1, 16
  %v0l_1 = or i32 %q0l_1, %h0lm_1
  %f0l_1 = uitofp i32 %v0l_1 to float
  %dl0_1 = fmul float %f0l_1, %xl0_1

  %q0hr_1 = lshr i32 %qsw_1, 4
  %q0h_1 = and i32 %q0hr_1, 15
  %h0h_1 = shl i32 %qhs_1, 3
  %h0hm_1 = and i32 %h0h_1, 16
  %v0h_1 = or i32 %q0h_1, %h0hm_1
  %f0h_1 = uitofp i32 %v0h_1 to float
  %dh0_1 = fmul float %f0h_1, %xh0_1

  ; Byte 1
  %qsw1_1 = lshr i32 %qsw_1, 8
  %qhs1_1 = lshr i32 %qhs_1, 8
  %q1l_1 = and i32 %qsw1_1, 15
  %h1l_1 = shl i32 %qhs1_1, 4
  %h1lm_1 = and i32 %h1l_1, 16
  %v1l_1 = or i32 %q1l_1, %h1lm_1
  %f1l_1 = uitofp i32 %v1l_1 to float
  %dl1_1 = call float @llvm.fma.f32(float %f1l_1, float %xl1_1, float %dl0_1)

  %q1hr_1 = lshr i32 %qsw1_1, 4
  %q1h_1 = and i32 %q1hr_1, 15
  %h1h_1 = shl i32 %qhs1_1, 3
  %h1hm_1 = and i32 %h1h_1, 16
  %v1h_1 = or i32 %q1h_1, %h1hm_1
  %f1h_1 = uitofp i32 %v1h_1 to float
  %dh1_1 = call float @llvm.fma.f32(float %f1h_1, float %xh1_1, float %dh0_1)

  ; Byte 2
  %qsw2_1 = lshr i32 %qsw_1, 16
  %qhs2_1 = lshr i32 %qhs_1, 16
  %q2l_1 = and i32 %qsw2_1, 15
  %h2l_1 = shl i32 %qhs2_1, 4
  %h2lm_1 = and i32 %h2l_1, 16
  %v2l_1 = or i32 %q2l_1, %h2lm_1
  %f2l_1 = uitofp i32 %v2l_1 to float
  %dl2_1 = call float @llvm.fma.f32(float %f2l_1, float %xl2_1, float %dl1_1)

  %q2hr_1 = lshr i32 %qsw2_1, 4
  %q2h_1 = and i32 %q2hr_1, 15
  %h2h_1 = shl i32 %qhs2_1, 3
  %h2hm_1 = and i32 %h2h_1, 16
  %v2h_1 = or i32 %q2h_1, %h2hm_1
  %f2h_1 = uitofp i32 %v2h_1 to float
  %dh2_1 = call float @llvm.fma.f32(float %f2h_1, float %xh2_1, float %dh1_1)

  ; Byte 3
  %qsw3_1 = lshr i32 %qsw_1, 24
  %qhs3_1 = lshr i32 %qhs_1, 24
  %q3l_1 = and i32 %qsw3_1, 15
  %h3l_1 = shl i32 %qhs3_1, 4
  %h3lm_1 = and i32 %h3l_1, 16
  %v3l_1 = or i32 %q3l_1, %h3lm_1
  %f3l_1 = uitofp i32 %v3l_1 to float
  %dl3_1 = call float @llvm.fma.f32(float %f3l_1, float %xl3_1, float %dl2_1)

  %q3hr_1 = lshr i32 %qsw3_1, 4
  %q3h_1 = and i32 %q3hr_1, 15
  %h3h_1 = shl i32 %qhs3_1, 3
  %h3hm_1 = and i32 %h3h_1, 16
  %v3h_1 = or i32 %q3h_1, %h3hm_1
  %f3h_1 = uitofp i32 %v3h_1 to float
  %dh3_1 = call float @llvm.fma.f32(float %f3h_1, float %xh3_1, float %dh2_1)

  ; Combine dd0*dl3 - mm0*sxl + dd1*dh3 - mm1*sxh into acc!
  %neg_mm0_1 = fneg float %mm0_1
  %neg_mm1_1 = fneg float %mm1_1
  %t0_1 = call float @llvm.fma.f32(float %dd0_1, float %dl3_1, float %acc_m)
  %t1_1 = call float @llvm.fma.f32(float %neg_mm0_1, float %sxl_1, float %t0_1)
  %t2_1 = call float @llvm.fma.f32(float %dd1_1, float %dh3_1, float %t1_1)
  %acc2_n = call float @llvm.fma.f32(float %neg_mm1_1, float %sxh_1, float %t2_1)

  %bi2_n = add i32 %bi2, 2
  %m2    = icmp ult i32 %bi2_n, %nb_even
  br i1 %m2, label %loop2, label %chk_tail

chk_tail:
  %acc_t = phi float [ 0.0, %prep ], [ %acc2_n, %loop2 ]
  %has_t = icmp ult i32 %nb_even, %nb
  br i1 %has_t, label %tail, label %reduce

tail:
  %bt64  = zext i32 %nb_even to i64
  %bot   = mul i64 %bt64, 176
  %blkt  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %kbt   = shl i64 %bt64, 8
  %kot   = add i64 %kbt, %x_l_off64
  %pxt   = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %kot

  ; Block t: wave-uniform header + 1x i32 qs load (128B/wave!) + 1x i32 qh load (32B!) + 2x <4 x float> x loads!
  %d_t    = call float @w4_load_f16(ptr addrspace(1) %blkt)
  %pdm_t  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 2
  %dmin_t = call float @w4_load_f16(ptr addrspace(1) %pdm_t)
  %psc0_t = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 4
  %psc1_t = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 8
  %psc2_t = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 12
  %sw0_t  = load i32, ptr addrspace(1) %psc0_t, align 4
  %sw1_t  = load i32, ptr addrspace(1) %psc1_t, align 4
  %sw2_t  = load i32, ptr addrspace(1) %psc2_t, align 4

  %pqs_t  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qs_bo64
  %qsw_t  = load i32, ptr addrspace(1) %pqs_t, align 4
  %pqh_t  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qh_bo64
  %qhw_t  = load i32, ptr addrspace(1) %pqh_t, align 4

  %pxlo_t = getelementptr inbounds float, ptr addrspace(1) %pxt, i64 0
  %pxhi_t = getelementptr inbounds float, ptr addrspace(1) %pxt, i64 32
  %xlo_t  = load <4 x float>, ptr addrspace(1) %pxlo_t, align 16
  %xhi_t  = load <4 x float>, ptr addrspace(1) %pxhi_t, align 16

  ; Unpack ONLY this lane's 2 sub-block scales (is0=2*grp, is1=2*grp+1)!
  ; grp in {0,1}: s0=(sw0>>sc_sh)&63, s1=(sw0>>(sc_sh+8))&63; m0=(sw1>>sc_sh)&63, m1=(sw1>>(sc_sh+8))&63
  ; grp in {2,3}: a0=(sw2>>sc_sh)&15, a1=(sw2>>(sc_sh+8))&15, hi from sw0/sw1!
  %s0_lo_t = lshr i32 %sw0_t, %sc_sh
  %s1_lo_t = lshr i32 %s0_lo_t, 8
  %m0_lo_t = lshr i32 %sw1_t, %sc_sh
  %m1_lo_t = lshr i32 %m0_lo_t, 8

  %s0_a_t  = and i32 %s0_lo_t, 63
  %s1_a_t  = and i32 %s1_lo_t, 63
  %m0_a_t  = and i32 %m0_lo_t, 63
  %m1_a_t  = and i32 %m1_lo_t, 63

  %w2_s_t  = lshr i32 %sw2_t, %sc_sh
  %w2_n_t  = lshr i32 %w2_s_t, 8
  %b0l_t   = and i32 %w2_s_t, 15
  %b0h_t   = lshr i32 %w2_s_t, 4
  %b0hm_t  = and i32 %b0h_t, 15
  %b1l_t   = and i32 %w2_n_t, 15
  %b1h_t   = lshr i32 %w2_n_t, 4
  %b1hm_t  = and i32 %b1h_t, 15

  %s0_h2_t = lshr i32 %s0_lo_t, 2
  %s0_hm_t = and i32 %s0_h2_t, 48
  %s0_b_t  = or i32 %b0l_t, %s0_hm_t
  %m0_h2_t = lshr i32 %m0_lo_t, 2
  %m0_hm_t = and i32 %m0_h2_t, 48
  %m0_b_t  = or i32 %b0hm_t, %m0_hm_t

  %s1_h2_t = lshr i32 %s1_lo_t, 2
  %s1_hm_t = and i32 %s1_h2_t, 48
  %s1_b_t  = or i32 %b1l_t, %s1_hm_t
  %m1_h2_t = lshr i32 %m1_lo_t, 2
  %m1_hm_t = and i32 %m1_h2_t, 48
  %m1_b_t  = or i32 %b1hm_t, %m1_hm_t

  %sc0i_t  = select i1 %is_hi_grp, i32 %s0_b_t, i32 %s0_a_t
  %mn0i_t  = select i1 %is_hi_grp, i32 %m0_b_t, i32 %m0_a_t
  %sc1i_t  = select i1 %is_hi_grp, i32 %s1_b_t, i32 %s1_a_t
  %mn1i_t  = select i1 %is_hi_grp, i32 %m1_b_t, i32 %m1_a_t

  %sc0f_t  = uitofp i32 %sc0i_t to float
  %mn0f_t  = uitofp i32 %mn0i_t to float
  %sc1f_t  = uitofp i32 %sc1i_t to float
  %mn1f_t  = uitofp i32 %mn1i_t to float
  %dd0_t   = fmul float %d_t, %sc0f_t
  %mm0_t   = fmul float %dmin_t, %mn0f_t
  %dd1_t   = fmul float %d_t, %sc1f_t
  %mm1_t   = fmul float %dmin_t, %mn1f_t

  ; Compute 4 low-nibble + 4 high-nibble dot products (factoring out dd0, mm0, dd1, mm1 -> only 2 scale FMAs!)
  %xl0_t = extractelement <4 x float> %xlo_t, i32 0
  %xl1_t = extractelement <4 x float> %xlo_t, i32 1
  %xl2_t = extractelement <4 x float> %xlo_t, i32 2
  %xl3_t = extractelement <4 x float> %xlo_t, i32 3
  %xh0_t = extractelement <4 x float> %xhi_t, i32 0
  %xh1_t = extractelement <4 x float> %xhi_t, i32 1
  %xh2_t = extractelement <4 x float> %xhi_t, i32 2
  %xh3_t = extractelement <4 x float> %xhi_t, i32 3

  %sxl01_t = fadd float %xl0_t, %xl1_t
  %sxl23_t = fadd float %xl2_t, %xl3_t
  %sxl_t   = fadd float %sxl01_t, %sxl23_t
  %sxh01_t = fadd float %xh0_t, %xh1_t
  %sxh23_t = fadd float %xh2_t, %xh3_t
  %sxh_t   = fadd float %sxh01_t, %sxh23_t

  ; Shift qhw right by qh_sh (= 2*grp) so bit 0 of each byte is lo-highbit, bit 1 is hi-highbit!
  %qhs_t = lshr i32 %qhw_t, %qh_sh
  ; Byte 0
  %q0l_t = and i32 %qsw_t, 15
  %h0l_t = shl i32 %qhs_t, 4
  %h0lm_t = and i32 %h0l_t, 16
  %v0l_t = or i32 %q0l_t, %h0lm_t
  %f0l_t = uitofp i32 %v0l_t to float
  %dl0_t = fmul float %f0l_t, %xl0_t

  %q0hr_t = lshr i32 %qsw_t, 4
  %q0h_t = and i32 %q0hr_t, 15
  %h0h_t = shl i32 %qhs_t, 3
  %h0hm_t = and i32 %h0h_t, 16
  %v0h_t = or i32 %q0h_t, %h0hm_t
  %f0h_t = uitofp i32 %v0h_t to float
  %dh0_t = fmul float %f0h_t, %xh0_t

  ; Byte 1
  %qsw1_t = lshr i32 %qsw_t, 8
  %qhs1_t = lshr i32 %qhs_t, 8
  %q1l_t = and i32 %qsw1_t, 15
  %h1l_t = shl i32 %qhs1_t, 4
  %h1lm_t = and i32 %h1l_t, 16
  %v1l_t = or i32 %q1l_t, %h1lm_t
  %f1l_t = uitofp i32 %v1l_t to float
  %dl1_t = call float @llvm.fma.f32(float %f1l_t, float %xl1_t, float %dl0_t)

  %q1hr_t = lshr i32 %qsw1_t, 4
  %q1h_t = and i32 %q1hr_t, 15
  %h1h_t = shl i32 %qhs1_t, 3
  %h1hm_t = and i32 %h1h_t, 16
  %v1h_t = or i32 %q1h_t, %h1hm_t
  %f1h_t = uitofp i32 %v1h_t to float
  %dh1_t = call float @llvm.fma.f32(float %f1h_t, float %xh1_t, float %dh0_t)

  ; Byte 2
  %qsw2_t = lshr i32 %qsw_t, 16
  %qhs2_t = lshr i32 %qhs_t, 16
  %q2l_t = and i32 %qsw2_t, 15
  %h2l_t = shl i32 %qhs2_t, 4
  %h2lm_t = and i32 %h2l_t, 16
  %v2l_t = or i32 %q2l_t, %h2lm_t
  %f2l_t = uitofp i32 %v2l_t to float
  %dl2_t = call float @llvm.fma.f32(float %f2l_t, float %xl2_t, float %dl1_t)

  %q2hr_t = lshr i32 %qsw2_t, 4
  %q2h_t = and i32 %q2hr_t, 15
  %h2h_t = shl i32 %qhs2_t, 3
  %h2hm_t = and i32 %h2h_t, 16
  %v2h_t = or i32 %q2h_t, %h2hm_t
  %f2h_t = uitofp i32 %v2h_t to float
  %dh2_t = call float @llvm.fma.f32(float %f2h_t, float %xh2_t, float %dh1_t)

  ; Byte 3
  %qsw3_t = lshr i32 %qsw_t, 24
  %qhs3_t = lshr i32 %qhs_t, 24
  %q3l_t = and i32 %qsw3_t, 15
  %h3l_t = shl i32 %qhs3_t, 4
  %h3lm_t = and i32 %h3l_t, 16
  %v3l_t = or i32 %q3l_t, %h3lm_t
  %f3l_t = uitofp i32 %v3l_t to float
  %dl3_t = call float @llvm.fma.f32(float %f3l_t, float %xl3_t, float %dl2_t)

  %q3hr_t = lshr i32 %qsw3_t, 4
  %q3h_t = and i32 %q3hr_t, 15
  %h3h_t = shl i32 %qhs3_t, 3
  %h3hm_t = and i32 %h3h_t, 16
  %v3h_t = or i32 %q3h_t, %h3hm_t
  %f3h_t = uitofp i32 %v3h_t to float
  %dh3_t = call float @llvm.fma.f32(float %f3h_t, float %xh3_t, float %dh2_t)

  ; Combine dd0*dl3 - mm0*sxl + dd1*dh3 - mm1*sxh into acc!
  %neg_mm0_t = fneg float %mm0_t
  %neg_mm1_t = fneg float %mm1_t
  %t0_t = call float @llvm.fma.f32(float %dd0_t, float %dl3_t, float %acc_t)
  %t1_t = call float @llvm.fma.f32(float %neg_mm0_t, float %sxl_t, float %t0_t)
  %t2_t = call float @llvm.fma.f32(float %dd1_t, float %dh3_t, float %t1_t)
  %acc_tf = call float @llvm.fma.f32(float %neg_mm1_t, float %sxh_t, float %t2_t)

  br label %reduce

reduce:
  %acc_fin = phi float [ %acc_t, %chk_tail ], [ %acc_tf, %tail ]
  %sum = call float @w4_wave32_sum(float %acc_fin)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:

  %sc  = fmul float %sum, %scale
  %py  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y_idx
  store float %sc, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}


; End of Wave 4 DS41 kernels
