; jaikooo Phase 1A — Hand-Tuned Wave32 gfx1151 (RDNA 3.5) Math Kernels for Qwen4-35B-A3B
;
; All GEMV kernels use 1 Wave32 (32 lanes) per output row (or 4 waves/WG = 128 threads = 4 rows/WG),
; performing full Wave32 register-butterfly reductions via ds_swizzle / permlane16 / permlanex16
; with ZERO LDS barriers and ZERO atomics!
;
; Kernels:
;   1. rmsnorm_f32_w32             — Fused Wave32 RMSNorm (d_model=2048 or 8192)
;   2. gemv_q8_0_w32               — Standard GGUF Q8_0 GEMV (34B blocks, 32 elem/block)
;   3. gemv_i4r128_gguf_w32        — GGUF I4R128 GEMV (66B blocks, 128 elem/block, pre-rotated x)
;   4. gemv_jko_i4r128_w32         — jaikooo Native Pre-Swizzled Split-Stream I4R128 GEMV
;                                    (128-bit coalesced nibble loads + separate aligned fp16 scales!)
;   5. gemv_q6k_w32                — Standard GGUF Q6_K GEMV (210B blocks, 256 elem/block, LM Head)
;   6. fwht128_sign_f32_w32        — Wave32 register-only Fast Walsh-Hadamard Transform (N=128) + sign

target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

; ---------- Wave32 Register-Only Reduction Helper (ZERO LDS!) ----------
; Uses RDNA 3.5 ds_swizzle (XOR 1,2,4,8) + permlanex16 (XOR 16) -> 5 instructions total!
define internal float @wave32_sum_f32(float %val) alwaysinline {
entry:
  ; XOR 1 (within quad): swizzle pattern 0x041f
  %i0 = bitcast float %val to i32
  %s1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i0, i32 1055) ; (1<<10)|0x1f = 0x041f
  %f1 = bitcast i32 %s1 to float
  %v1 = fadd float %val, %f1

  ; XOR 2: (2<<10)|0x1f = 0x081f = 2079
  %i1 = bitcast float %v1 to i32
  %s2 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i1, i32 2079)
  %f2 = bitcast i32 %s2 to float
  %v2 = fadd float %v1, %f2

  ; XOR 4: (4<<10)|0x1f = 0x101f = 4127
  %i2 = bitcast float %v2 to i32
  %s4 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i2, i32 4127)
  %f4 = bitcast i32 %s4 to float
  %v4 = fadd float %v2, %f4

  ; XOR 8: (8<<10)|0x1f = 0x201f = 8223
  %i4 = bitcast float %v4 to i32
  %s8 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i4, i32 8223)
  %f8 = bitcast i32 %s8 to float
  %v8 = fadd float %v4, %f8

  ; XOR 16 (swap lower 16 lanes <-> upper 16 lanes) via RDNA3 permlanex16
  ; fi=0 (identity within 16-lane half: 0x76543210, 0xfedcba98)
  %i8 = bitcast float %v8 to i32
  %s16 = call i32 @llvm.amdgcn.permlanex16(i32 %i8, i32 %i8, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %f16 = bitcast i32 %s16 to float
  %v16 = fadd float %v8, %f16
  ret float %v16
}

; ---------- 1. Wave32 Register-Only FWHT-128 + Sign Multiply ----------
; Each Wave32 transforms ONE 128-element block (4 floats/lane: e0,e1,e2,e3 at indices lane, lane+32, lane+64, lane+96).
; Wait: standard contiguous layout: lane t holds [4*t, 4*t+1, 4*t+2, 4*t+3] ->
;   step 1 (intra-lane: (0,1),(2,3)), step 2 (intra-lane: (0,2),(1,3)),
;   steps 4,8,16,32 (ds_swizzle XOR 1,2,4,8), step 64 (permlanex16 XOR 16)!
; Total: ZERO LDS, ~25 cycles per 128-dim block!
define internal float @wave32_xor_f32(float %v, i32 %swizzle_pat) alwaysinline {
  %iv = bitcast float %v to i32
  %sv = call i32 @llvm.amdgcn.ds.swizzle(i32 %iv, i32 %swizzle_pat)
  %fv = bitcast i32 %sv to float
  ret float %fv
}

define internal float @wave32_xor16_f32(float %v) alwaysinline {
  %iv = bitcast float %v to i32
  %sv = call i32 @llvm.amdgcn.permlanex16(i32 %iv, i32 %iv, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %fv = bitcast i32 %sv to float
  ret float %fv
}

define amdgpu_kernel void @fwht128_sign_f32_w32(
    ptr addrspace(1) noalias readonly %in_x,
    ptr addrspace(1) noalias readonly %sign_f16,
    ptr addrspace(1) noalias writeonly %out_y,
    i32 %has_sign) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x() ; 0..31
  %blk  = call i32 @llvm.amdgcn.workgroup.id.x() ; block index (each block = 128 floats)
  %blk_off = shl i32 %blk, 7
  %l4 = shl i32 %lane, 2
  %idx = add i32 %blk_off, %l4
  %idx64 = zext i32 %idx to i64

  %px = getelementptr inbounds float, ptr addrspace(1) %in_x, i64 %idx64
  %v4 = load <4 x float>, ptr addrspace(1) %px, align 16
  %x0_0 = extractelement <4 x float> %v4, i32 0
  %x1_0 = extractelement <4 x float> %v4, i32 1
  %x2_0 = extractelement <4 x float> %v4, i32 2
  %x3_0 = extractelement <4 x float> %v4, i32 3

  %use_s = icmp ne i32 %has_sign, 0
  br i1 %use_s, label %apply_sign, label %no_sign

apply_sign:
  %ps = getelementptr inbounds half, ptr addrspace(1) %sign_f16, i64 %idx64
  %s4h = load <4 x half>, ptr addrspace(1) %ps, align 8
  %s4f = fpext <4 x half> %s4h to <4 x float>
  %s0 = extractelement <4 x float> %s4f, i32 0
  %s1 = extractelement <4 x float> %s4f, i32 1
  %s2 = extractelement <4 x float> %s4f, i32 2
  %s3 = extractelement <4 x float> %s4f, i32 3
  %sx0 = fmul float %x0_0, %s0
  %sx1 = fmul float %x1_0, %s1
  %sx2 = fmul float %x2_0, %s2
  %sx3 = fmul float %x3_0, %s3
  br label %do_fwht

no_sign:
  br label %do_fwht

do_fwht:
  %a0 = phi float [ %sx0, %apply_sign ], [ %x0_0, %no_sign ]
  %a1 = phi float [ %sx1, %apply_sign ], [ %x1_0, %no_sign ]
  %a2 = phi float [ %sx2, %apply_sign ], [ %x2_0, %no_sign ]
  %a3 = phi float [ %sx3, %apply_sign ], [ %x3_0, %no_sign ]

  ; Step 1 (stride 1, intra-lane)
  %b0 = fadd float %a0, %a1
  %b1 = fsub float %a0, %a1
  %b2 = fadd float %a2, %a3
  %b3 = fsub float %a2, %a3

  ; Step 2 (stride 2, intra-lane)
  %c0 = fadd float %b0, %b2
  %c1 = fadd float %b1, %b3
  %c2 = fsub float %b0, %b2
  %c3 = fsub float %b1, %b3

  ; Step 4 (stride 4 = lane XOR 1, swizzle 1055)
  %bit0 = and i32 %lane, 1
  %neg0 = icmp ne i32 %bit0, 0
  %p0_0 = call float @wave32_xor_f32(float %c0, i32 1055)
  %p0_1 = call float @wave32_xor_f32(float %c1, i32 1055)
  %p0_2 = call float @wave32_xor_f32(float %c2, i32 1055)
  %p0_3 = call float @wave32_xor_f32(float %c3, i32 1055)
  %d0_add = fadd float %c0, %p0_0
  %d0_sub = fsub float %p0_0, %c0
  %d0 = select i1 %neg0, float %d0_sub, float %d0_add
  %d1_add = fadd float %c1, %p0_1
  %d1_sub = fsub float %p0_1, %c1
  %d1 = select i1 %neg0, float %d1_sub, float %d1_add
  %d2_add = fadd float %c2, %p0_2
  %d2_sub = fsub float %p0_2, %c2
  %d2 = select i1 %neg0, float %d2_sub, float %d2_add
  %d3_add = fadd float %c3, %p0_3
  %d3_sub = fsub float %p0_3, %c3
  %d3 = select i1 %neg0, float %d3_sub, float %d3_add

  ; Step 8 (stride 8 = lane XOR 2, swizzle 2079)
  %bit1 = and i32 %lane, 2
  %neg1 = icmp ne i32 %bit1, 0
  %p1_0 = call float @wave32_xor_f32(float %d0, i32 2079)
  %p1_1 = call float @wave32_xor_f32(float %d1, i32 2079)
  %p1_2 = call float @wave32_xor_f32(float %d2, i32 2079)
  %p1_3 = call float @wave32_xor_f32(float %d3, i32 2079)
  %e0_a = fadd float %d0, %p1_0
  %e0_s = fsub float %p1_0, %d0
  %e0 = select i1 %neg1, float %e0_s, float %e0_a
  %e1_a = fadd float %d1, %p1_1
  %e1_s = fsub float %p1_1, %d1
  %e1 = select i1 %neg1, float %e1_s, float %e1_a
  %e2_a = fadd float %d2, %p1_2
  %e2_s = fsub float %p1_2, %d2
  %e2 = select i1 %neg1, float %e2_s, float %e2_a
  %e3_a = fadd float %d3, %p1_3
  %e3_s = fsub float %p1_3, %d3
  %e3 = select i1 %neg1, float %e3_s, float %e3_a

  ; Step 16 (stride 16 = lane XOR 4, swizzle 4127)
  %bit2 = and i32 %lane, 4
  %neg2 = icmp ne i32 %bit2, 0
  %p2_0 = call float @wave32_xor_f32(float %e0, i32 4127)
  %p2_1 = call float @wave32_xor_f32(float %e1, i32 4127)
  %p2_2 = call float @wave32_xor_f32(float %e2, i32 4127)
  %p2_3 = call float @wave32_xor_f32(float %e3, i32 4127)
  %f0_a = fadd float %e0, %p2_0
  %f0_s = fsub float %p2_0, %e0
  %f0 = select i1 %neg2, float %f0_s, float %f0_a
  %f1_a = fadd float %e1, %p2_1
  %f1_s = fsub float %p2_1, %e1
  %f1 = select i1 %neg2, float %f1_s, float %f1_a
  %f2_a = fadd float %e2, %p2_2
  %f2_s = fsub float %p2_2, %e2
  %f2 = select i1 %neg2, float %f2_s, float %f2_a
  %f3_a = fadd float %e3, %p2_3
  %f3_s = fsub float %p2_3, %e3
  %f3 = select i1 %neg2, float %f3_s, float %f3_a

  ; Step 32 (stride 32 = lane XOR 8, swizzle 8223)
  %bit3 = and i32 %lane, 8
  %neg3 = icmp ne i32 %bit3, 0
  %p3_0 = call float @wave32_xor_f32(float %f0, i32 8223)
  %p3_1 = call float @wave32_xor_f32(float %f1, i32 8223)
  %p3_2 = call float @wave32_xor_f32(float %f2, i32 8223)
  %p3_3 = call float @wave32_xor_f32(float %f3, i32 8223)
  %g0_a = fadd float %f0, %p3_0
  %g0_s = fsub float %p3_0, %f0
  %g0 = select i1 %neg3, float %g0_s, float %g0_a
  %g1_a = fadd float %f1, %p3_1
  %g1_s = fsub float %p3_1, %f1
  %g1 = select i1 %neg3, float %g1_s, float %g1_a
  %g2_a = fadd float %f2, %p3_2
  %g2_s = fsub float %p3_2, %f2
  %g2 = select i1 %neg3, float %g2_s, float %g2_a
  %g3_a = fadd float %f3, %p3_3
  %g3_s = fsub float %p3_3, %f3
  %g3 = select i1 %neg3, float %g3_s, float %g3_a

  ; Step 64 (stride 64 = lane XOR 16, permlanex16)
  %bit4 = and i32 %lane, 16
  %neg4 = icmp ne i32 %bit4, 0
  %p4_0 = call float @wave32_xor16_f32(float %g0)
  %p4_1 = call float @wave32_xor16_f32(float %g1)
  %p4_2 = call float @wave32_xor16_f32(float %g2)
  %p4_3 = call float @wave32_xor16_f32(float %g3)
  %h0_a = fadd float %g0, %p4_0
  %h0_s = fsub float %p4_0, %g0
  %h0 = select i1 %neg4, float %h0_s, float %h0_a
  %h1_a = fadd float %g1, %p4_1
  %h1_s = fsub float %p4_1, %g1
  %h1 = select i1 %neg4, float %h1_s, float %h1_a
  %h2_a = fadd float %g2, %p4_2
  %h2_s = fsub float %p4_2, %g2
  %h2 = select i1 %neg4, float %h2_s, float %h2_a
  %h3_a = fadd float %g3, %p4_3
  %h3_s = fsub float %p4_3, %g3
  %h3 = select i1 %neg4, float %h3_s, float %h3_a

  ; Scale by 1/sqrt(128) = 0.08838834764831845f
  %o0 = fmul float %h0, 0x3FB6A09E60000000
  %o1 = fmul float %h1, 0x3FB6A09E60000000
  %o2 = fmul float %h2, 0x3FB6A09E60000000
  %o3 = fmul float %h3, 0x3FB6A09E60000000

  %r0 = insertelement <4 x float> undef, float %o0, i32 0
  %r1 = insertelement <4 x float> %r0, float %o1, i32 1
  %r2 = insertelement <4 x float> %r1, float %o2, i32 2
  %r3 = insertelement <4 x float> %r2, float %o3, i32 3

  %py = getelementptr inbounds float, ptr addrspace(1) %out_y, i64 %idx64
  store <4 x float> %r3, ptr addrspace(1) %py, align 16
  ret void
}

; ---------- 2. Wave32 GGUF Q8_0 GEMV (4 waves/WG = 128 threads = 4 rows/WG) ----------
; W is [N, K] in Q8_0 (K multiple of 32; each 32-elem block = 2B fp16 d + 32B int8 qs = 34B)
; Each Wave32 processes 1 output row; lane t handles 1 int8 per block (or 1 block per lane!).
;Wait: 1 BLOCK per lane (32 blocks/iter = 1024 cols/iter) vs 4 elems/lane (8 lanes/block -> 4 blocks/wave = 128 cols/iter)!
; Let's do 4 lanes/block (8 int8s per lane = 64-bit load) -> 8 blocks per Wave32 step = 256 cols/step!
; Even cleaner and super coalesced: lane t (0..31) reads 1 block? No, 34B stride is uncoalesced across lanes!
; Better: 16 lanes per 2 blocks or 8 lanes per block (4 int8 = i32 load, 4B stride across lanes = 100% coalesced within block!).
; Let's do 8 lanes per Q8_0 block -> 4 blocks per wave step (128 elements/step), 4-byte aligned int32 loads!
define amdgpu_kernel void @gemv_q8_0_w32(
    ptr addrspace(1) noalias readonly %w_q8,
    ptr addrspace(1) noalias readonly %x_f32,
    ptr addrspace(1) noalias writeonly %y_f32,
    i32 %N,
    i32 %K) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x() ; 0..127 (4 waves)
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5                      ; 0..3
  %lane  = and i32 %tid, 31                      ; 0..31
  %row0  = shl i32 %gid, 2
  %row   = add i32 %row0, %wave
  %in_n  = icmp ult i32 %row, %N
  br i1 %in_n, label %setup, label %exit

setup:
  %nblk     = lshr i32 %K, 5                     ; K / 32 blocks per row
  %nblk64   = zext i32 %nblk to i64
  %row_b    = mul i64 %nblk64, 34
  %row64    = zext i32 %row to i64
  %row_off  = mul i64 %row64, %row_b
  %w_row    = getelementptr inbounds i8, ptr addrspace(1) %w_q8, i64 %row_off

  ; 8 lanes per block -> sub_blk = lane / 8 (0..3), sub_lane = lane & 7 (0..7)
  %sub_blk  = lshr i32 %lane, 3
  %sub_lane = and i32 %lane, 7
  %q_off4   = shl i32 %sub_lane, 2               ; 0,4,8,12,16,20,24,28
  br label %loop_cond

loop_cond:
  %b   = phi i32 [ %sub_blk, %setup ], [ %b_next, %loop_body ]
  %acc = phi float [ 0.0, %setup ], [ %acc_next, %loop_body ]
  %cmp = icmp ult i32 %b, %nblk
  br i1 %cmp, label %loop_body, label %reduce

loop_body:
  %b64    = zext i32 %b to i64
  %boff   = mul i64 %b64, 34
  %pb     = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  ; Load fp16 scale d
  %dh     = load half, ptr addrspace(1) %pb, align 2
  %df     = fpext half %dh to float
  ; Load 4 signed int8 weights at pb + 2 + q_off4
  %q_off  = add i32 %q_off4, 2
  %q_off64 = zext i32 %q_off to i64
  %pq     = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %q_off64
  %q4     = load <4 x i8>, ptr addrspace(1) %pq, align 2
  %q4i    = sext <4 x i8> %q4 to <4 x i32>
  %q4f    = sitofp <4 x i32> %q4i to <4 x float>

  ; Load corresponding 4 x_f32 values
  %k_base = shl i32 %b, 5
  %k_idx  = add i32 %k_base, %q_off4
  %k64    = zext i32 %k_idx to i64
  %px     = getelementptr inbounds float, ptr addrspace(1) %x_f32, i64 %k64
  %x4     = load <4 x float>, ptr addrspace(1) %px, align 16

  %prod   = fmul <4 x float> %q4f, %x4
  %p0     = extractelement <4 x float> %prod, i32 0
  %p1     = extractelement <4 x float> %prod, i32 1
  %p2     = extractelement <4 x float> %prod, i32 2
  %p3     = extractelement <4 x float> %prod, i32 3
  %s01    = fadd float %p0, %p1
  %s23    = fadd float %p2, %p3
  %bsum   = fadd float %s01, %s23
  %acc_next = call float @llvm.fma.f32(float %df, float %bsum, float %acc)

  %b_next = add i32 %b, 4
  br label %loop_cond

reduce:
  %total  = call float @wave32_sum_f32(float %acc)
  %is_l0  = icmp eq i32 %lane, 0
  br i1 %is_l0, label %write_out, label %exit

write_out:
  %py = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %row64
  store float %total, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; ---------- 3. Wave32 GGUF I4R128 GEMV (66B blocks, 128 elems/block) ----------
; Each block has 64 nibble bytes (lo=elem 0..63, hi=elem 64..127, bias +8) + 2B fp16 d at offset 64.
; All 32 lanes cooperate on ONE 128-elem block at a time -> lane t reads 2 bytes (bytes 2t, 2t+1 -> 4 weights)!
; 32 lanes * 2B = 64B = EXACTLY ONE 64-byte coalesced cacheline per block!
define amdgpu_kernel void @gemv_i4r128_gguf_w32(
    ptr addrspace(1) noalias readonly %w_i4,
    ptr addrspace(1) noalias readonly %x_rot,
    ptr addrspace(1) noalias writeonly %y_f32,
    i32 %N,
    i32 %K) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x() ; 0..127 (4 waves)
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %row0  = shl i32 %gid, 2
  %row   = add i32 %row0, %wave
  %in_n  = icmp ult i32 %row, %N
  br i1 %in_n, label %setup, label %exit

setup:
  %nblk    = lshr i32 %K, 7                      ; K / 128
  %nblk64  = zext i32 %nblk to i64
  %row_b   = mul i64 %nblk64, 66
  %row64   = zext i32 %row to i64
  %row_off = mul i64 %row64, %row_b
  %w_row   = getelementptr inbounds i8, ptr addrspace(1) %w_i4, i64 %row_off
  %l2      = shl i32 %lane, 1                    ; 0,2,4,...,62
  %l2_64   = zext i32 %l2 to i64
  br label %loop_cond

loop_cond:
  %b   = phi i32 [ 0, %setup ], [ %b_next, %loop_body ]
  %acc = phi float [ 0.0, %setup ], [ %acc_next, %loop_body ]
  %cmp = icmp ult i32 %b, %nblk
  br i1 %cmp, label %loop_body, label %reduce

loop_body:
  %b64   = zext i32 %b to i64
  %boff  = mul i64 %b64, 66
  %pb    = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  ; Load fp16 scale at offset 64 (uniform across wave -> scalar load!)
  %pd    = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 64
  %dh    = load half, ptr addrspace(1) %pd, align 2
  %df    = fpext half %dh to float

  ; Load 2 nibble bytes -> 4 weights: lo0, lo1 (at l2, l2+1) and hi0, hi1 (at l2+64, l2+65)
  %pq    = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %l2_64
  %raw16 = load i16, ptr addrspace(1) %pq, align 2
  %raw32 = zext i16 %raw16 to i32

  %lo0_u = and i32 %raw32, 15
  %hi0_u = and i32 %raw32, 240
  %hi0_s = lshr i32 %hi0_u, 4
  %b1_u  = lshr i32 %raw32, 8
  %lo1_u = and i32 %b1_u, 15
  %hi1_s = lshr i32 %b1_u, 4

  %q_lo0 = sitofp i32 %lo0_u to float
  %q_lo1 = sitofp i32 %lo1_u to float
  %q_hi0 = sitofp i32 %hi0_s to float
  %q_hi1 = sitofp i32 %hi1_s to float
  %w_lo0 = fsub float %q_lo0, 8.0
  %w_lo1 = fsub float %q_lo1, 8.0
  %w_hi0 = fsub float %q_hi0, 8.0
  %w_hi1 = fsub float %q_hi1, 8.0

  %k_blk = shl i32 %b, 7
  %k_lo  = add i32 %k_blk, %l2
  %k_hi  = add i32 %k_lo, 64
  %klo64 = zext i32 %k_lo to i64
  %khi64 = zext i32 %k_hi to i64
  %px_lo = getelementptr inbounds float, ptr addrspace(1) %x_rot, i64 %klo64
  %px_hi = getelementptr inbounds float, ptr addrspace(1) %x_rot, i64 %khi64
  %xlo2  = load <2 x float>, ptr addrspace(1) %px_lo, align 8
  %xhi2  = load <2 x float>, ptr addrspace(1) %px_hi, align 8
  %x_lo0 = extractelement <2 x float> %xlo2, i32 0
  %x_lo1 = extractelement <2 x float> %xlo2, i32 1
  %x_hi0 = extractelement <2 x float> %xhi2, i32 0
  %x_hi1 = extractelement <2 x float> %xhi2, i32 1

  %t0    = fmul float %w_lo0, %x_lo0
  %t1    = call float @llvm.fma.f32(float %w_lo1, float %x_lo1, float %t0)
  %t2    = call float @llvm.fma.f32(float %w_hi0, float %x_hi0, float %t1)
  %t3    = call float @llvm.fma.f32(float %w_hi1, float %x_hi1, float %t2)
  %acc_next = call float @llvm.fma.f32(float %df, float %t3, float %acc)

  %b_next = add i32 %b, 1
  br label %loop_cond

reduce:
  %total = call float @wave32_sum_f32(float %acc)
  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %write_out, label %exit

write_out:
  %py = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %row64
  store float %total, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; ---------- 4. jaikooo Native Pre-Swizzled Split-Stream .jko I4R128 GEMV ----------
; Offline layout in .jko:
;   q_nibbles: [N, K/128, 64B]  -> Pure 64-byte aligned, NO embedded scales!
;   d_scales:  [N, K/128] half  -> Separate contiguous FP16 stream -> 100% scalar-cached!
;   Processes 2 blocks per wave step (4 bytes = i32 per lane, or 4 blocks = 16 bytes = global_load_b128 per lane!)
;   Here: 1 Wave32 processes 4 output rows? No, 1 Wave32 processes 1 row, loading 4 blocks (256B = 8B/lane = global_load_b64)
;   OR 8 blocks (512B = 16B/lane = global_load_b128!!).
;   With K=2048 -> K/128 = 16 blocks! 8 blocks/iter = JUST 2 ITERATIONS OF global_load_b128!!
;   Wait: let's swizzle on disk as [N, K/128, 64B] where each lane reads 16 contiguous bytes = 32 weights
;   from 1/4 of a 512-byte (8-block) super-tile:
;     Super-tile (8 blocks = 1024 cols = 512 bytes):
;       lane l (0..31): blk_in_st = l >> 2 (0..7), chunk = l & 3 (0..3) -> reads 16 bytes (bytes chunk*16..chunk*16+15) of block blk_in_st!
;     WAIT A SECOND!! Look at that geometry:
;       32 lanes = 8 blocks x 4 chunks of 16 bytes = 512 BYTES = ONE SINGLE 100%-COALESCED global_load_b128!!
;       ZERO strided gaps, ZERO unaligned loads, 100% coalesced 512-byte LPDDR5X burst per instruction!!
define amdgpu_kernel void @gemv_jko_i4r128_w32(
    ptr addrspace(1) noalias readonly %w_nibbles,
    ptr addrspace(1) noalias readonly %w_scales,
    ptr addrspace(1) noalias readonly %x_rot,
    ptr addrspace(1) noalias writeonly %y_f32,
    i32 %N,
    i32 %K) #3 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x() ; 0..127 (4 waves = 4 rows/WG)
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %row0  = shl i32 %gid, 2
  %row   = add i32 %row0, %wave
  %in_n  = icmp ult i32 %row, %N
  br i1 %in_n, label %setup, label %exit

setup:
  %nblk      = lshr i32 %K, 7                      ; K / 128 (multiple of 8 for K>=1024, or handle step 8)
  %nblk64    = zext i32 %nblk to i64
  %row64     = zext i32 %row to i64
  %row_nib_off = mul i64 %row64, %nblk64
  %row_nib_b = shl i64 %row_nib_off, 6             ; * 64 bytes per block
  %wn_row    = getelementptr inbounds i8, ptr addrspace(1) %w_nibbles, i64 %row_nib_b
  %ws_row    = getelementptr inbounds half, ptr addrspace(1) %w_scales, i64 %row_nib_off

  ; lane l (0..31): sub_blk = l >> 2 (0..7), chunk = l & 3 (0..3 -> bytes 0,16,32,48)
  %sub_blk   = lshr i32 %lane, 2
  %chunk     = and i32 %lane, 3
  %c_off     = shl i32 %chunk, 4                   ; 0, 16, 32, 48
  %lane_b16  = shl i32 %lane, 4                    ; lane * 16 bytes -> 0..496 contiguous!
  %lane_b16_64 = zext i32 %lane_b16 to i64
  br label %loop_cond

loop_cond:
  %sb  = phi i32 [ 0, %setup ], [ %sb_next, %loop_body ]
  %acc = phi float [ 0.0, %setup ], [ %acc_next, %loop_body ]
  %b   = add i32 %sb, %sub_blk
  %cmp = icmp ult i32 %b, %nblk
  br i1 %cmp, label %loop_body, label %reduce

loop_body:
  ; ONE 128-bit coalesced global_load_b128 across all 32 lanes = 512 bytes contiguous!
  %sb64   = zext i32 %sb to i64
  %st_off = shl i64 %sb64, 6                       ; sb * 64 bytes
  %q_off  = add i64 %st_off, %lane_b16_64
  %pq     = getelementptr inbounds i8, ptr addrspace(1) %wn_row, i64 %q_off
  %raw4   = load <4 x i32>, ptr addrspace(1) %pq, align 16

  ; Load scale half for this lane's block b
  %b64    = zext i32 %b to i64
  %pd     = getelementptr inbounds half, ptr addrspace(1) %ws_row, i64 %b64
  %dh     = load half, ptr addrspace(1) %pd, align 2
  %df     = fpext half %dh to float

  ; Load corresponding 16 lo floats (at b*128 + c_off) and 16 hi floats (at b*128 + c_off + 64)
  %k_blk  = shl i32 %b, 7
  %k_lo   = add i32 %k_blk, %c_off
  %k_hi   = add i32 %k_lo, 64
  %klo64  = zext i32 %k_lo to i64
  %khi64  = zext i32 %k_hi to i64

  %px_l0  = getelementptr inbounds float, ptr addrspace(1) %x_rot, i64 %klo64
  %px_h0  = getelementptr inbounds float, ptr addrspace(1) %x_rot, i64 %khi64

  ; Unroll 4 x i32 words (each i32 = 4 bytes = 4 lo weights + 4 hi weights)
  %w0 = extractelement <4 x i32> %raw4, i32 0
  %w1 = extractelement <4 x i32> %raw4, i32 1
  %w2 = extractelement <4 x i32> %raw4, i32 2
  %w3 = extractelement <4 x i32> %raw4, i32 3

  %xl0 = load <4 x float>, ptr addrspace(1) %px_l0, align 16
  %xh0 = load <4 x float>, ptr addrspace(1) %px_h0, align 16
  %s0  = call float @dot4_i4_word(i32 %w0, <4 x float> %xl0, <4 x float> %xh0)

  %px_l1 = getelementptr inbounds float, ptr addrspace(1) %px_l0, i64 4
  %px_h1 = getelementptr inbounds float, ptr addrspace(1) %px_h0, i64 4
  %xl1 = load <4 x float>, ptr addrspace(1) %px_l1, align 16
  %xh1 = load <4 x float>, ptr addrspace(1) %px_h1, align 16
  %s1  = call float @dot4_i4_word(i32 %w1, <4 x float> %xl1, <4 x float> %xh1)

  %px_l2 = getelementptr inbounds float, ptr addrspace(1) %px_l0, i64 8
  %px_h2 = getelementptr inbounds float, ptr addrspace(1) %px_h0, i64 8
  %xl2 = load <4 x float>, ptr addrspace(1) %px_l2, align 16
  %xh2 = load <4 x float>, ptr addrspace(1) %px_h2, align 16
  %s2  = call float @dot4_i4_word(i32 %w2, <4 x float> %xl2, <4 x float> %xh2)

  %px_l3 = getelementptr inbounds float, ptr addrspace(1) %px_l0, i64 12
  %px_h3 = getelementptr inbounds float, ptr addrspace(1) %px_h0, i64 12
  %xl3 = load <4 x float>, ptr addrspace(1) %px_l3, align 16
  %xh3 = load <4 x float>, ptr addrspace(1) %px_h3, align 16
  %s3  = call float @dot4_i4_word(i32 %w3, <4 x float> %xl3, <4 x float> %xh3)

  %s01 = fadd float %s0, %s1
  %s23 = fadd float %s2, %s3
  %st  = fadd float %s01, %s23
  %acc_next = call float @llvm.fma.f32(float %df, float %st, float %acc)

  %sb_next = add i32 %sb, 8
  br label %loop_cond

reduce:
  %total = call float @wave32_sum_f32(float %acc)
  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %write_out, label %exit

write_out:
  %py = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %row64
  store float %total, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

define internal float @dot4_i4_word(i32 %word, <4 x float> %xl, <4 x float> %xh) alwaysinline {
  %b0 = and i32 %word, 255
  %b1 = and i32 %word, 65280
  %b1s = lshr i32 %b1, 8
  %b2 = and i32 %word, 16711680
  %b2s = lshr i32 %b2, 16
  %b3s = lshr i32 %word, 24

  %nl0 = and i32 %b0, 15
  %nh0 = lshr i32 %b0, 4
  %nl1 = and i32 %b1s, 15
  %nh1 = lshr i32 %b1s, 4
  %nl2 = and i32 %b2s, 15
  %nh2 = lshr i32 %b2s, 4
  %nl3 = and i32 %b3s, 15
  %nh3 = lshr i32 %b3s, 4

  %nl0_f = uitofp i32 %nl0 to float
  %nh0_f = uitofp i32 %nh0 to float
  %nl1_f = uitofp i32 %nl1 to float
  %nh1_f = uitofp i32 %nh1 to float
  %nl2_f = uitofp i32 %nl2 to float
  %nh2_f = uitofp i32 %nh2 to float
  %nl3_f = uitofp i32 %nl3 to float
  %nh3_f = uitofp i32 %nh3 to float

  %fl0 = fsub float %nl0_f, 8.0
  %fh0 = fsub float %nh0_f, 8.0
  %fl1 = fsub float %nl1_f, 8.0
  %fh1 = fsub float %nh1_f, 8.0
  %fl2 = fsub float %nl2_f, 8.0
  %fh2 = fsub float %nh2_f, 8.0
  %fl3 = fsub float %nl3_f, 8.0
  %fh3 = fsub float %nh3_f, 8.0

  %xl0 = extractelement <4 x float> %xl, i32 0
  %xl1 = extractelement <4 x float> %xl, i32 1
  %xl2 = extractelement <4 x float> %xl, i32 2
  %xl3 = extractelement <4 x float> %xl, i32 3
  %xh0 = extractelement <4 x float> %xh, i32 0
  %xh1 = extractelement <4 x float> %xh, i32 1
  %xh2 = extractelement <4 x float> %xh, i32 2
  %xh3 = extractelement <4 x float> %xh, i32 3

  %a0 = fmul float %fl0, %xl0
  %a1 = call float @llvm.fma.f32(float %fh0, float %xh0, float %a0)
  %a2 = call float @llvm.fma.f32(float %fl1, float %xl1, float %a1)
  %a3 = call float @llvm.fma.f32(float %fh1, float %xh1, float %a2)
  %a4 = call float @llvm.fma.f32(float %fl2, float %xl2, float %a3)
  %a5 = call float @llvm.fma.f32(float %fh2, float %xh2, float %a4)
  %a6 = call float @llvm.fma.f32(float %fl3, float %xl3, float %a5)
  %a7 = call float @llvm.fma.f32(float %fh3, float %xh3, float %a6)
  ret float %a7
}

; ---------- 5. Wave32 GGUF Q6_K GEMV (210B blocks, 256 elems/block — LM Head!) ----------
; All 32 lanes process ONE 256-elem Q6_K block per iteration:
;   lane l (0..31) computes 4 weights in half 0 + 4 weights in half 1 = 8 weights/lane!
define amdgpu_kernel void @gemv_q6k_w32(
    ptr addrspace(1) noalias readonly %w_q6k,
    ptr addrspace(1) noalias readonly %x_f32,
    ptr addrspace(1) noalias writeonly %y_f32,
    i32 %N,
    i32 %K) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x() ; 0..127 (4 waves = 4 rows/WG)
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %row0  = shl i32 %gid, 2
  %row   = add i32 %row0, %wave
  %in_n  = icmp ult i32 %row, %N
  br i1 %in_n, label %setup, label %exit

setup:
  %nblk    = lshr i32 %K, 8                      ; K / 256
  %nblk64  = zext i32 %nblk to i64
  %row_b   = mul i64 %nblk64, 210
  %row64   = zext i32 %row to i64
  %row_off = mul i64 %row64, %row_b
  %w_row   = getelementptr inbounds i8, ptr addrspace(1) %w_q6k, i64 %row_off
  %lane64  = zext i32 %lane to i64
  %is      = lshr i32 %lane, 4                   ; 0 or 1
  %is64    = zext i32 %is to i64
  br label %loop_cond

loop_cond:
  %b   = phi i32 [ 0, %setup ], [ %b_next, %loop_body ]
  %acc = phi float [ 0.0, %setup ], [ %acc_next, %loop_body ]
  %cmp = icmp ult i32 %b, %nblk
  br i1 %cmp, label %loop_body, label %reduce

loop_body:
  %b64   = zext i32 %b to i64
  %boff  = mul i64 %b64, 210
  %pb    = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  %pd    = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 208
  %dh    = load half, ptr addrspace(1) %pd, align 2
  %df    = fpext half %dh to float

  %k_blk = shl i32 %b, 8
  ; Half 0 (ql=0, qh=128, sc=192, x_off=0)
  %h0    = call float @q6k_half_lane(ptr addrspace(1) %pb, i64 0, i64 128, i64 192, ptr addrspace(1) %x_f32, i32 %k_blk, i32 %lane, i64 %lane64, i64 %is64)
  ; Half 1 (ql=64, qh=160, sc=200, x_off=128)
  %k_h1  = add i32 %k_blk, 128
  %h1    = call float @q6k_half_lane(ptr addrspace(1) %pb, i64 64, i64 160, i64 200, ptr addrspace(1) %x_f32, i32 %k_h1, i32 %lane, i64 %lane64, i64 %is64)
  %hsum  = fadd float %h0, %h1
  %acc_next = call float @llvm.fma.f32(float %df, float %hsum, float %acc)

  %b_next = add i32 %b, 1
  br label %loop_cond

reduce:
  %total = call float @wave32_sum_f32(float %acc)
  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %write_out, label %exit

write_out:
  %py = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %row64
  store float %total, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

define internal float @q6k_half_lane(
    ptr addrspace(1) %pb, i64 %ql_base, i64 %qh_base, i64 %sc_base,
    ptr addrspace(1) %x_f32, i32 %k_base, i32 %lane, i64 %lane64, i64 %is64) alwaysinline {
  %ql0_off = add i64 %ql_base, %lane64
  %ql1_off = add i64 %ql0_off, 32
  %qh_off  = add i64 %qh_base, %lane64
  %pql0    = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %ql0_off
  %pql1    = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %ql1_off
  %pqh     = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %qh_off

  %ql0_b = load i8, ptr addrspace(1) %pql0, align 1
  %ql1_b = load i8, ptr addrspace(1) %pql1, align 1
  %qh_b  = load i8, ptr addrspace(1) %pqh, align 1
  %ql0   = zext i8 %ql0_b to i32
  %ql1   = zext i8 %ql1_b to i32
  %qh    = zext i8 %qh_b to i32

  ; 4 quantized signed 6-bit ints (-32..31)
  %q1_lo = and i32 %ql0, 15
  %q1_hi = shl i32 %qh, 4
  %q1_h2 = and i32 %q1_hi, 48
  %q1_u  = or i32 %q1_lo, %q1_h2
  %q1_i  = sub i32 %q1_u, 32

  %q2_lo = and i32 %ql1, 15
  %q2_hi = shl i32 %qh, 2
  %q2_h2 = and i32 %q2_hi, 48
  %q2_u  = or i32 %q2_lo, %q2_h2
  %q2_i  = sub i32 %q2_u, 32

  %q3_lo = lshr i32 %ql0, 4
  %q3_h2 = and i32 %qh, 48
  %q3_u  = or i32 %q3_lo, %q3_h2
  %q3_i  = sub i32 %q3_u, 32

  %q4_lo = lshr i32 %ql1, 4
  %q4_hi = lshr i32 %qh, 2
  %q4_h2 = and i32 %q4_hi, 48
  %q4_u  = or i32 %q4_lo, %q4_h2
  %q4_i  = sub i32 %q4_u, 32

  ; 4 int8 scales at sc_base + is + {0,2,4,6}
  %sc0_off = add i64 %sc_base, %is64
  %sc2_off = add i64 %sc0_off, 2
  %sc4_off = add i64 %sc0_off, 4
  %sc6_off = add i64 %sc0_off, 6
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %sc0_off
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %sc2_off
  %psc4 = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %sc4_off
  %psc6 = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %sc6_off
  %sc0_b = load i8, ptr addrspace(1) %psc0, align 1
  %sc2_b = load i8, ptr addrspace(1) %psc2, align 1
  %sc4_b = load i8, ptr addrspace(1) %psc4, align 1
  %sc6_b = load i8, ptr addrspace(1) %psc6, align 1
  %sc0 = sext i8 %sc0_b to i32
  %sc2 = sext i8 %sc2_b to i32
  %sc4 = sext i8 %sc4_b to i32
  %sc6 = sext i8 %sc6_b to i32

  %w1 = sitofp i32 %q1_i to float
  %w2 = sitofp i32 %q2_i to float
  %w3 = sitofp i32 %q3_i to float
  %w4 = sitofp i32 %q4_i to float
  %s1 = sitofp i32 %sc0 to float
  %s2 = sitofp i32 %sc2 to float
  %s3 = sitofp i32 %sc4 to float
  %s4 = sitofp i32 %sc6 to float
  %ws1 = fmul float %w1, %s1
  %ws2 = fmul float %w2, %s2
  %ws3 = fmul float %w3, %s3
  %ws4 = fmul float %w4, %s4

  %k0 = add i32 %k_base, %lane
  %k0_64 = zext i32 %k0 to i64
  %k1_64 = add i64 %k0_64, 32
  %k2_64 = add i64 %k0_64, 64
  %k3_64 = add i64 %k0_64, 96
  %px0 = getelementptr inbounds float, ptr addrspace(1) %x_f32, i64 %k0_64
  %px1 = getelementptr inbounds float, ptr addrspace(1) %x_f32, i64 %k1_64
  %px2 = getelementptr inbounds float, ptr addrspace(1) %x_f32, i64 %k2_64
  %px3 = getelementptr inbounds float, ptr addrspace(1) %x_f32, i64 %k3_64
  %x0 = load float, ptr addrspace(1) %px0, align 4
  %x1 = load float, ptr addrspace(1) %px1, align 4
  %x2 = load float, ptr addrspace(1) %px2, align 4
  %x3 = load float, ptr addrspace(1) %px3, align 4

  %m0 = fmul float %ws1, %x0
  %m1 = call float @llvm.fma.f32(float %ws2, float %x1, float %m0)
  %m2 = call float @llvm.fma.f32(float %ws3, float %x2, float %m1)
  %m3 = call float @llvm.fma.f32(float %ws4, float %x3, float %m2)
  ret float %m3
}

; ---------- 6. Batched Q8_0 GEMM (B in 1..8): reads weights ONCE for up to 8 tokens! ----------
; x_batch: [B, K], y_batch: [B, N], Grid: ((N+3)/4)*128, WG=128
define internal float @dot4_f32_vec(<4 x float> %w, ptr addrspace(1) %px) alwaysinline {
  %x   = load <4 x float>, ptr addrspace(1) %px, align 16
  %p   = fmul <4 x float> %w, %x
  %p0  = extractelement <4 x float> %p, i32 0
  %p1  = extractelement <4 x float> %p, i32 1
  %p2  = extractelement <4 x float> %p, i32 2
  %p3  = extractelement <4 x float> %p, i32 3
  %s01 = fadd float %p0, %p1
  %s23 = fadd float %p2, %p3
  %s   = fadd float %s01, %s23
  ret float %s
}


; ---------- 7. Batched .jko Split-Stream I4R128 GEMM (B in 1..8): ONE global_load_b128 for 8 tokens! ----------
define internal float @dot4_jko_16(i32 %w0, i32 %w1, i32 %w2, i32 %w3, ptr addrspace(1) %px_l0, ptr addrspace(1) %px_h0) alwaysinline {
  %xl0 = load <4 x float>, ptr addrspace(1) %px_l0, align 16
  %xh0 = load <4 x float>, ptr addrspace(1) %px_h0, align 16
  %s0  = call float @dot4_i4_word(i32 %w0, <4 x float> %xl0, <4 x float> %xh0)
  %px_l1 = getelementptr inbounds float, ptr addrspace(1) %px_l0, i64 4
  %px_h1 = getelementptr inbounds float, ptr addrspace(1) %px_h0, i64 4
  %xl1 = load <4 x float>, ptr addrspace(1) %px_l1, align 16
  %xh1 = load <4 x float>, ptr addrspace(1) %px_h1, align 16
  %s1  = call float @dot4_i4_word(i32 %w1, <4 x float> %xl1, <4 x float> %xh1)
  %px_l2 = getelementptr inbounds float, ptr addrspace(1) %px_l0, i64 8
  %px_h2 = getelementptr inbounds float, ptr addrspace(1) %px_h0, i64 8
  %xl2 = load <4 x float>, ptr addrspace(1) %px_l2, align 16
  %xh2 = load <4 x float>, ptr addrspace(1) %px_h2, align 16
  %s2  = call float @dot4_i4_word(i32 %w2, <4 x float> %xl2, <4 x float> %xh2)
  %px_l3 = getelementptr inbounds float, ptr addrspace(1) %px_l0, i64 12
  %px_h3 = getelementptr inbounds float, ptr addrspace(1) %px_h0, i64 12
  %xl3 = load <4 x float>, ptr addrspace(1) %px_l3, align 16
  %xh3 = load <4 x float>, ptr addrspace(1) %px_h3, align 16
  %s3  = call float @dot4_i4_word(i32 %w3, <4 x float> %xl3, <4 x float> %xh3)
  %s01 = fadd float %s0, %s1
  %s23 = fadd float %s2, %s3
  %st  = fadd float %s01, %s23
  ret float %st
}


; ---------- 8. Batched Q6_K LM-Head GEMM (B in 1..8): reads 417 MB LM Head ONCE for 8 tokens! ----------
define internal <4 x float> @q6k_load_half_ws(
    ptr addrspace(1) %pb, i64 %ql_base, i64 %qh_base, i64 %sc_base,
    i64 %lane64, i64 %is64) alwaysinline {
  %ql0_off = add i64 %ql_base, %lane64
  %ql1_off = add i64 %ql0_off, 32
  %qh_off  = add i64 %qh_base, %lane64
  %pql0    = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %ql0_off
  %pql1    = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %ql1_off
  %pqh     = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %qh_off

  %ql0_b = load i8, ptr addrspace(1) %pql0, align 1
  %ql1_b = load i8, ptr addrspace(1) %pql1, align 1
  %qh_b  = load i8, ptr addrspace(1) %pqh, align 1
  %ql0   = zext i8 %ql0_b to i32
  %ql1   = zext i8 %ql1_b to i32
  %qh    = zext i8 %qh_b to i32

  %q1_lo = and i32 %ql0, 15
  %q1_hi = shl i32 %qh, 4
  %q1_h2 = and i32 %q1_hi, 48
  %q1_u  = or i32 %q1_lo, %q1_h2
  %q1_i  = sub i32 %q1_u, 32

  %q2_lo = and i32 %ql1, 15
  %q2_hi = shl i32 %qh, 2
  %q2_h2 = and i32 %q2_hi, 48
  %q2_u  = or i32 %q2_lo, %q2_h2
  %q2_i  = sub i32 %q2_u, 32

  %q3_lo = lshr i32 %ql0, 4
  %q3_h2 = and i32 %qh, 48
  %q3_u  = or i32 %q3_lo, %q3_h2
  %q3_i  = sub i32 %q3_u, 32

  %q4_lo = lshr i32 %ql1, 4
  %q4_hi = lshr i32 %qh, 2
  %q4_h2 = and i32 %q4_hi, 48
  %q4_u  = or i32 %q4_lo, %q4_h2
  %q4_i  = sub i32 %q4_u, 32

  %sc0_off = add i64 %sc_base, %is64
  %sc2_off = add i64 %sc0_off, 2
  %sc4_off = add i64 %sc0_off, 4
  %sc6_off = add i64 %sc0_off, 6
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %sc0_off
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %sc2_off
  %psc4 = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %sc4_off
  %psc6 = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %sc6_off
  %sc0_b = load i8, ptr addrspace(1) %psc0, align 1
  %sc2_b = load i8, ptr addrspace(1) %psc2, align 1
  %sc4_b = load i8, ptr addrspace(1) %psc4, align 1
  %sc6_b = load i8, ptr addrspace(1) %psc6, align 1
  %sc0 = sext i8 %sc0_b to i32
  %sc2 = sext i8 %sc2_b to i32
  %sc4 = sext i8 %sc4_b to i32
  %sc6 = sext i8 %sc6_b to i32

  %w1 = sitofp i32 %q1_i to float
  %w2 = sitofp i32 %q2_i to float
  %w3 = sitofp i32 %q3_i to float
  %w4 = sitofp i32 %q4_i to float
  %s1 = sitofp i32 %sc0 to float
  %s2 = sitofp i32 %sc2 to float
  %s3 = sitofp i32 %sc4 to float
  %s4 = sitofp i32 %sc6 to float
  %ws1 = fmul float %w1, %s1
  %ws2 = fmul float %w2, %s2
  %ws3 = fmul float %w3, %s3
  %ws4 = fmul float %w4, %s4

  %v0 = insertelement <4 x float> undef, float %ws1, i32 0
  %v1 = insertelement <4 x float> %v0,   float %ws2, i32 1
  %v2 = insertelement <4 x float> %v1,   float %ws3, i32 2
  %v3 = insertelement <4 x float> %v2,   float %ws4, i32 3
  ret <4 x float> %v3
}

define internal float @q6k_dot8_one(<4 x float> %ws0, <4 x float> %ws1, ptr addrspace(1) %x_base, i64 %k0_64) alwaysinline {
  %k1_64 = add i64 %k0_64, 32
  %k2_64 = add i64 %k0_64, 64
  %k3_64 = add i64 %k0_64, 96
  %k4_64 = add i64 %k0_64, 128
  %k5_64 = add i64 %k0_64, 160
  %k6_64 = add i64 %k0_64, 192
  %k7_64 = add i64 %k0_64, 224

  %px0 = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %k0_64
  %px1 = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %k1_64
  %px2 = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %k2_64
  %px3 = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %k3_64
  %px4 = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %k4_64
  %px5 = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %k5_64
  %px6 = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %k6_64
  %px7 = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %k7_64

  %x0 = load float, ptr addrspace(1) %px0, align 4
  %x1 = load float, ptr addrspace(1) %px1, align 4
  %x2 = load float, ptr addrspace(1) %px2, align 4
  %x3 = load float, ptr addrspace(1) %px3, align 4
  %x4 = load float, ptr addrspace(1) %px4, align 4
  %x5 = load float, ptr addrspace(1) %px5, align 4
  %x6 = load float, ptr addrspace(1) %px6, align 4
  %x7 = load float, ptr addrspace(1) %px7, align 4

  %w0 = extractelement <4 x float> %ws0, i32 0
  %w1 = extractelement <4 x float> %ws0, i32 1
  %w2 = extractelement <4 x float> %ws0, i32 2
  %w3 = extractelement <4 x float> %ws0, i32 3
  %w4 = extractelement <4 x float> %ws1, i32 0
  %w5 = extractelement <4 x float> %ws1, i32 1
  %w6 = extractelement <4 x float> %ws1, i32 2
  %w7 = extractelement <4 x float> %ws1, i32 3

  %m0 = fmul float %w0, %x0
  %m1 = call float @llvm.fma.f32(float %w1, float %x1, float %m0)
  %m2 = call float @llvm.fma.f32(float %w2, float %x2, float %m1)
  %m3 = call float @llvm.fma.f32(float %w3, float %x3, float %m2)
  %m4 = call float @llvm.fma.f32(float %w4, float %x4, float %m3)
  %m5 = call float @llvm.fma.f32(float %w5, float %x5, float %m4)
  %m6 = call float @llvm.fma.f32(float %w6, float %x6, float %m5)
  %m7 = call float @llvm.fma.f32(float %w7, float %x7, float %m6)
  ret float %m7
}


; ---------- 9. Batched Q4_K GEMM (B in 1..8) for 100%-GPU DFlash2 on gfx1151! ----------
; Each 256-elem Q4_K block = 144 bytes: [2B d][2B dmin][12B scales][128B qs].
; All 32 lanes cooperate on 1 block/iter: lane l processes 4 groups g=0..3 (8 weights/lane),
; reading weights ONCE into 2 VGPRs and dotting against B=1..8 input vectors!
define internal <2 x float> @q4k_unpack_pair(
    ptr addrspace(1) %pb, i32 %g, float %d, float %dmin, i64 %lane64) alwaysinline {
  %j0   = shl i32 %g, 1
  %j1   = or i32 %j0, 1
  %lt4  = icmp ult i32 %g, 2
  br i1 %lt4, label %lo_sc, label %hi_sc

lo_sc:
  %j0_64  = zext i32 %j0 to i64
  %j1_64  = zext i32 %j1 to i64
  %o_d0   = add i64 %j0_64, 4
  %o_m0   = add i64 %j0_64, 8
  %o_d1   = add i64 %j1_64, 4
  %o_m1   = add i64 %j1_64, 8
  %pd0l   = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %o_d0
  %pm0l   = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %o_m0
  %pd1l   = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %o_d1
  %pm1l   = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %o_m1
  %bd0l   = load i8, ptr addrspace(1) %pd0l, align 1
  %bm0l   = load i8, ptr addrspace(1) %pm0l, align 1
  %bd1l   = load i8, ptr addrspace(1) %pd1l, align 1
  %bm1l   = load i8, ptr addrspace(1) %pm1l, align 1
  %sd0l   = and i8 %bd0l, 63
  %sm0l   = and i8 %bm0l, 63
  %sd1l   = and i8 %bd1l, 63
  %sm1l   = and i8 %bm1l, 63
  %id0l   = zext i8 %sd0l to i32
  %im0l   = zext i8 %sm0l to i32
  %id1l   = zext i8 %sd1l to i32
  %im1l   = zext i8 %sm1l to i32
  br label %got_sc

hi_sc:
  %j0h_64 = zext i32 %j0 to i64
  %j1h_64 = zext i32 %j1 to i64
  ; q[j+4] -> pb + 4 + j + 4 = pb + j + 8
  ; q[j-4] -> pb + 4 + j - 4 = pb + j
  ; q[j]   -> pb + 4 + j
  %o_p4_0 = add i64 %j0h_64, 8
  %o_m4_0 = add i64 %j0h_64, 0
  %o_z0   = add i64 %j0h_64, 4
  %o_p4_1 = add i64 %j1h_64, 8
  %o_m4_1 = add i64 %j1h_64, 0
  %o_z1   = add i64 %j1h_64, 4
  %pp4_0  = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %o_p4_0
  %pm4_0  = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %o_m4_0
  %pz0    = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %o_z0
  %pp4_1  = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %o_p4_1
  %pm4_1  = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %o_m4_1
  %pz1    = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %o_z1
  %bp4_0_b = load i8, ptr addrspace(1) %pp4_0, align 1
  %bm4_0_b = load i8, ptr addrspace(1) %pm4_0, align 1
  %bz0_b   = load i8, ptr addrspace(1) %pz0,   align 1
  %bp4_1_b = load i8, ptr addrspace(1) %pp4_1, align 1
  %bm4_1_b = load i8, ptr addrspace(1) %pm4_1, align 1
  %bz1_b   = load i8, ptr addrspace(1) %pz1,   align 1
  %bp4_0   = zext i8 %bp4_0_b to i32
  %bm4_0   = zext i8 %bm4_0_b to i32
  %bz0     = zext i8 %bz0_b   to i32
  %bp4_1   = zext i8 %bp4_1_b to i32
  %bm4_1   = zext i8 %bm4_1_b to i32
  %bz1     = zext i8 %bz1_b   to i32
  %d0_lo  = and i32 %bp4_0, 15
  %d0_hi  = lshr i32 %bm4_0, 6
  %d0_hs  = shl i32 %d0_hi, 4
  %id0h   = or i32 %d0_lo, %d0_hs
  %m0_lo  = lshr i32 %bp4_0, 4
  %m0_hi  = lshr i32 %bz0, 6
  %m0_hs  = shl i32 %m0_hi, 4
  %im0h   = or i32 %m0_lo, %m0_hs
  %d1_lo  = and i32 %bp4_1, 15
  %d1_hi  = lshr i32 %bm4_1, 6
  %d1_hs  = shl i32 %d1_hi, 4
  %id1h   = or i32 %d1_lo, %d1_hs
  %m1_lo  = lshr i32 %bp4_1, 4
  %m1_hi  = lshr i32 %bz1, 6
  %m1_hs  = shl i32 %m1_hi, 4
  %im1h   = or i32 %m1_lo, %m1_hs
  br label %got_sc

got_sc:
  %id0 = phi i32 [ %id0l, %lo_sc ], [ %id0h, %hi_sc ]
  %im0 = phi i32 [ %im0l, %lo_sc ], [ %im0h, %hi_sc ]
  %id1 = phi i32 [ %id1l, %lo_sc ], [ %id1h, %hi_sc ]
  %im1 = phi i32 [ %im1l, %lo_sc ], [ %im1h, %hi_sc ]

  %fd0 = uitofp i32 %id0 to float
  %fm0 = uitofp i32 %im0 to float
  %fd1 = uitofp i32 %id1 to float
  %fm1 = uitofp i32 %im1 to float
  %sc0 = fmul float %d, %fd0
  %mn0 = fmul float %dmin, %fm0
  %sc1 = fmul float %d, %fd1
  %mn1 = fmul float %dmin, %fm1

  %g32   = shl i32 %g, 5
  %g32_64 = zext i32 %g32 to i64
  %qo0   = add i64 %g32_64, 16
  %qo    = add i64 %qo0, %lane64
  %pq    = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %qo
  %qb_u8 = load i8, ptr addrspace(1) %pq, align 1
  %qb    = zext i8 %qb_u8 to i32
  %qlo   = and i32 %qb, 15
  %qhi   = lshr i32 %qb, 4
  %flo   = uitofp i32 %qlo to float
  %fhi   = uitofp i32 %qhi to float
  %wlo0  = fmul float %sc0, %flo
  %wlo   = fsub float %wlo0, %mn0
  %whi0  = fmul float %sc1, %fhi
  %whi   = fsub float %whi0, %mn1

  %r0 = insertelement <2 x float> undef, float %wlo, i32 0
  %r1 = insertelement <2 x float> %r0,   float %whi, i32 1
  ret <2 x float> %r1
}


; ============================================================================
; Stage 3: Native gfx1151 RDNA 3.5 v_wmma_i32_16x16x16_iu8 Matrix-Core Prefill & Verify!
; ============================================================================

define internal float @wave32_max_f32(float %val) alwaysinline {
  %i0 = bitcast float %val to i32
  %s1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i0, i32 1055)
  %f1 = bitcast i32 %s1 to float
  %v1 = call float @llvm.maxnum.f32(float %val, float %f1)
  %i1 = bitcast float %v1 to i32
  %s2 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i1, i32 2079)
  %f2 = bitcast i32 %s2 to float
  %v2 = call float @llvm.maxnum.f32(float %v1, float %f2)
  %i2 = bitcast float %v2 to i32
  %s4 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i2, i32 4127)
  %f4 = bitcast i32 %s4 to float
  %v4 = call float @llvm.maxnum.f32(float %v2, float %f4)
  %i4 = bitcast float %v4 to i32
  %s8 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i4, i32 8223)
  %f8 = bitcast i32 %s8 to float
  %v8 = call float @llvm.maxnum.f32(float %v4, float %f8)
  %i8 = bitcast float %v8 to i32
  %s16 = call i32 @llvm.amdgcn.permlanex16(i32 %i8, i32 %i8, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %f16 = bitcast i32 %s16 to float
  %v16 = call float @llvm.maxnum.f32(float %v8, float %f16)
  ret float %v16
}

; Quantize [M, K] FP32 activations -> per-32-block symmetric INT8 x_i8[M, K] + x_sc[M, K/32]
; Grid: (M * (K / 32)) * 32, WG: 32 (1 Wave32 per 32-element block, ZERO LDS!)
define amdgpu_kernel void @quant_f32_to_q8_32_w32(
    ptr addrspace(1) noalias readonly %x_f32,
    ptr addrspace(1) noalias writeonly %x_i8,
    ptr addrspace(1) noalias writeonly %x_sc,
    i32 %total_blks) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x() ; 0..31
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
  %is_f16 = icmp eq ptr addrspace(1) %x_sc, null
  br i1 %is_f16, label %wr_f16, label %do_q8
wr_f16:
  %vh    = fptrunc float %v to half
  %ph    = getelementptr inbounds half, ptr addrspace(1) %x_i8, i64 %idx
  store half %vh, ptr addrspace(1) %ph, align 2
  br label %exit
do_q8:
  %av    = call float @llvm.fabs.f32(float %v)
  %amax  = call float @wave32_max_f32(float %av)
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
  ; Pack 4 adjacent lanes into 1 coalesced store i32 align 4 (4x fewer byte store transactions!)
  %qb1   = call i32 @llvm.amdgcn.ds.swizzle(i32 %qb0, i32 1055) ; xor 1
  %qb1s  = shl i32 %qb1, 8
  %qp01  = or i32 %qb0, %qb1s
  %qp23  = call i32 @llvm.amdgcn.ds.swizzle(i32 %qp01, i32 2079) ; xor 2
  %qp23s = shl i32 %qp23, 16
  %q32   = or i32 %qp01, %qp23s
  %l3    = and i32 %lane, 3
  %is4   = icmp eq i32 %l3, 0
  br i1 %is4, label %wr_q32, label %chk_sc

wr_q32:
  %pq    = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %idx
  store i32 %q32, ptr addrspace(1) %pq, align 4
  br label %chk_sc

chk_sc:
  %is0   = icmp eq i32 %lane, 0
  br i1 %is0, label %wr_sc, label %exit

wr_sc:
  %ps    = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %blk64
  store float %sc, ptr addrspace(1) %ps, align 4
  br label %exit

exit:
  ret void
}

; Native RDNA 3.5 v_wmma_i32_16x16x16_iu8 Q8_0 GEMM: Y[M, N] = X[M, K] @ W_q8[N, K]^T
; Grid: (num_n_tiles * num_m_tiles) * 128, WG: 128 (4 waves/WG = 16M x 64N tile per WG!)
; Each Wave32 computes a 16M x 16N tile using 2 WMMA instructions per 32-element Q8_0 block!
; Hardware-verified gfx1151 lane layout:
;   A = X (m = lane & 15), B = W (n = lane & 15)
;   D[i] (i=0..7) on lane L = output (m = 2*i + (L >> 4), n = L & 15)!
define amdgpu_kernel void @gemm_q8_0_wmma_w32(
    ptr addrspace(1) noalias readonly %w_q8,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias writeonly %y_f32,
    i32 %N,
    i32 %K,
    i32 %M) #3 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x() ; 0..127
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5                      ; 0..3
  %lane  = and i32 %tid, 31                      ; 0..31
  %col   = and i32 %lane, 15                     ; 0..15 (n_local for B and D; m_local for A!)
  %half  = lshr i32 %lane, 4                     ; 0 or 1 (even/odd m rows in D)

  %N_t64 = add i32 %N, 63
  %n_wgx = lshr i32 %N_t64, 6 ; ceil(N / 64)
  %m_tile = udiv i32 %gid, %n_wgx
  %n_wg   = urem i32 %gid, %n_wgx
  %m_base = shl i32 %m_tile, 4                   ; m_tile * 16
  %n_wg64 = shl i32 %n_wg, 6
  %w16    = shl i32 %wave, 4
  %n_base = add i32 %n_wg64, %w16                ; n_wg * 64 + wave * 16
  %ok_n   = icmp ult i32 %n_base, %N
  br i1 %ok_n, label %setup, label %exit

setup:
  %nblk    = lshr i32 %K, 5
  %nblk64  = zext i32 %nblk to i64
  %K64     = zext i32 %K to i64
  %N64     = zext i32 %N to i64
  %row_b   = mul i64 %nblk64, 34

  ; Clamp n_idx and m_idx to valid bounds for safe loads
  %Nm1     = sub i32 %N, 1
  %n_raw   = add i32 %n_base, %col
  %n_ok    = icmp ult i32 %n_raw, %N
  %n_clmp  = select i1 %n_ok, i32 %n_raw, i32 %Nm1
  %n_c64   = zext i32 %n_clmp to i64
  %w_off   = mul i64 %n_c64, %row_b
  %w_row   = getelementptr inbounds i8, ptr addrspace(1) %w_q8, i64 %w_off

  %Mm1     = sub i32 %M, 1
  %m_raw   = add i32 %m_base, %col
  %m_ok    = icmp ult i32 %m_raw, %M
  %m_clmp  = select i1 %m_ok, i32 %m_raw, i32 %Mm1
  %m_c64   = zext i32 %m_clmp to i64
  %x_off   = mul i64 %m_c64, %K64
  %x_row   = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x_off

  ; Precompute the 8 clamped x_sc row base pointers for m_i = m_base + 2*i + half (i=0..7)
  %m0_r = add i32 %m_base, %half
  %m0_v = icmp ult i32 %m0_r, %M
  %m0_c = select i1 %m0_v, i32 %m0_r, i32 %Mm1
  %m0_64 = zext i32 %m0_c to i64
  %xo0   = mul i64 %m0_64, %nblk64
  %pxs0  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xo0

  %m1_r = add i32 %m0_r, 2
  %m1_v = icmp ult i32 %m1_r, %M
  %m1_c = select i1 %m1_v, i32 %m1_r, i32 %Mm1
  %m1_64 = zext i32 %m1_c to i64
  %xo1   = mul i64 %m1_64, %nblk64
  %pxs1  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xo1

  %m2_r = add i32 %m0_r, 4
  %m2_v = icmp ult i32 %m2_r, %M
  %m2_c = select i1 %m2_v, i32 %m2_r, i32 %Mm1
  %m2_64 = zext i32 %m2_c to i64
  %xo2   = mul i64 %m2_64, %nblk64
  %pxs2  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xo2

  %m3_r = add i32 %m0_r, 6
  %m3_v = icmp ult i32 %m3_r, %M
  %m3_c = select i1 %m3_v, i32 %m3_r, i32 %Mm1
  %m3_64 = zext i32 %m3_c to i64
  %xo3   = mul i64 %m3_64, %nblk64
  %pxs3  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xo3

  %m4_r = add i32 %m0_r, 8
  %m4_v = icmp ult i32 %m4_r, %M
  %m4_c = select i1 %m4_v, i32 %m4_r, i32 %Mm1
  %m4_64 = zext i32 %m4_c to i64
  %xo4   = mul i64 %m4_64, %nblk64
  %pxs4  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xo4

  %m5_r = add i32 %m0_r, 10
  %m5_v = icmp ult i32 %m5_r, %M
  %m5_c = select i1 %m5_v, i32 %m5_r, i32 %Mm1
  %m5_64 = zext i32 %m5_c to i64
  %xo5   = mul i64 %m5_64, %nblk64
  %pxs5  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xo5

  %m6_r = add i32 %m0_r, 12
  %m6_v = icmp ult i32 %m6_r, %M
  %m6_c = select i1 %m6_v, i32 %m6_r, i32 %Mm1
  %m6_64 = zext i32 %m6_c to i64
  %xo6   = mul i64 %m6_64, %nblk64
  %pxs6  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xo6

  %m7_r = add i32 %m0_r, 14
  %m7_v = icmp ult i32 %m7_r, %M
  %m7_c = select i1 %m7_v, i32 %m7_r, i32 %Mm1
  %m7_64 = zext i32 %m7_c to i64
  %xo7   = mul i64 %m7_64, %nblk64
  %pxs7  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xo7
  br label %k_loop

k_loop:
  %b  = phi i32 [ 0, %setup ], [ %b_n, %k_body ]
  %f0 = phi float [ 0.0, %setup ], [ %f0_n, %k_body ]
  %f1 = phi float [ 0.0, %setup ], [ %f1_n, %k_body ]
  %f2 = phi float [ 0.0, %setup ], [ %f2_n, %k_body ]
  %f3 = phi float [ 0.0, %setup ], [ %f3_n, %k_body ]
  %f4 = phi float [ 0.0, %setup ], [ %f4_n, %k_body ]
  %f5 = phi float [ 0.0, %setup ], [ %f5_n, %k_body ]
  %f6 = phi float [ 0.0, %setup ], [ %f6_n, %k_body ]
  %f7 = phi float [ 0.0, %setup ], [ %f7_n, %k_body ]
  %ck = icmp ult i32 %b, %nblk
  br i1 %ck, label %k_body, label %store_out

k_body:
  %b64  = zext i32 %b to i64
  %boff = mul i64 %b64, 34
  %pw   = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  %dh   = load half, ptr addrspace(1) %pw, align 2
  %wd   = fpext half %dh to float
  %pw0  = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 2
  %pw1  = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 18
  %wb0  = load <4 x i32>, ptr addrspace(1) %pw0, align 2
  %wb1  = load <4 x i32>, ptr addrspace(1) %pw1, align 2

  %koff = shl i64 %b64, 5
  %px0  = getelementptr inbounds i8, ptr addrspace(1) %x_row, i64 %koff
  %px1  = getelementptr inbounds i8, ptr addrspace(1) %px0, i64 16
  %xa0  = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xa1  = load <4 x i32>, ptr addrspace(1) %px1, align 16

  ; TWO hardware RDNA 3.5 INT8 WMMA instructions = 8,192 MACs!
  %acc0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0, i1 true, <4 x i32> %wb0, <8 x i32> zeroinitializer, i1 false)
  %acc1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1, i1 true, <4 x i32> %wb1, <8 x i32> %acc0, i1 false)

  %i0 = extractelement <8 x i32> %acc1, i32 0
  %i1 = extractelement <8 x i32> %acc1, i32 1
  %i2 = extractelement <8 x i32> %acc1, i32 2
  %i3 = extractelement <8 x i32> %acc1, i32 3
  %i4 = extractelement <8 x i32> %acc1, i32 4
  %i5 = extractelement <8 x i32> %acc1, i32 5
  %i6 = extractelement <8 x i32> %acc1, i32 6
  %i7 = extractelement <8 x i32> %acc1, i32 7

  %d0 = sitofp i32 %i0 to float
  %d1 = sitofp i32 %i1 to float
  %d2 = sitofp i32 %i2 to float
  %d3 = sitofp i32 %i3 to float
  %d4 = sitofp i32 %i4 to float
  %d5 = sitofp i32 %i5 to float
  %d6 = sitofp i32 %i6 to float
  %d7 = sitofp i32 %i7 to float

  %ps0 = getelementptr inbounds float, ptr addrspace(1) %pxs0, i64 %b64
  %s0  = load float, ptr addrspace(1) %ps0, align 4
  %sc0 = fmul float %wd, %s0
  %f0_n = call float @llvm.fma.f32(float %d0, float %sc0, float %f0)

  %ps1 = getelementptr inbounds float, ptr addrspace(1) %pxs1, i64 %b64
  %s1  = load float, ptr addrspace(1) %ps1, align 4
  %sc1 = fmul float %wd, %s1
  %f1_n = call float @llvm.fma.f32(float %d1, float %sc1, float %f1)

  %ps2 = getelementptr inbounds float, ptr addrspace(1) %pxs2, i64 %b64
  %s2  = load float, ptr addrspace(1) %ps2, align 4
  %sc2 = fmul float %wd, %s2
  %f2_n = call float @llvm.fma.f32(float %d2, float %sc2, float %f2)

  %ps3 = getelementptr inbounds float, ptr addrspace(1) %pxs3, i64 %b64
  %s3  = load float, ptr addrspace(1) %ps3, align 4
  %sc3 = fmul float %wd, %s3
  %f3_n = call float @llvm.fma.f32(float %d3, float %sc3, float %f3)

  %ps4 = getelementptr inbounds float, ptr addrspace(1) %pxs4, i64 %b64
  %s4  = load float, ptr addrspace(1) %ps4, align 4
  %sc4 = fmul float %wd, %s4
  %f4_n = call float @llvm.fma.f32(float %d4, float %sc4, float %f4)

  %ps5 = getelementptr inbounds float, ptr addrspace(1) %pxs5, i64 %b64
  %s5  = load float, ptr addrspace(1) %ps5, align 4
  %sc5 = fmul float %wd, %s5
  %f5_n = call float @llvm.fma.f32(float %d5, float %sc5, float %f5)

  %ps6 = getelementptr inbounds float, ptr addrspace(1) %pxs6, i64 %b64
  %s6  = load float, ptr addrspace(1) %ps6, align 4
  %sc6 = fmul float %wd, %s6
  %f6_n = call float @llvm.fma.f32(float %d6, float %sc6, float %f6)

  %ps7 = getelementptr inbounds float, ptr addrspace(1) %pxs7, i64 %b64
  %s7  = load float, ptr addrspace(1) %ps7, align 4
  %sc7 = fmul float %wd, %s7
  %f7_n = call float @llvm.fma.f32(float %d7, float %sc7, float %f7)

  %b_n = add i32 %b, 1
  br label %k_loop

store_out:
  br i1 %n_ok, label %w0, label %exit

w0:
  br i1 %m0_v, label %w0s, label %w1
w0s:
  %ym0 = mul i64 %m0_64, %N64
  %yo0 = add i64 %ym0, %n_c64
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo0
  store float %f0, ptr addrspace(1) %py0, align 4
  br label %w1
w1:
  br i1 %m1_v, label %w1s, label %w2
w1s:
  %ym1 = mul i64 %m1_64, %N64
  %yo1 = add i64 %ym1, %n_c64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo1
  store float %f1, ptr addrspace(1) %py1, align 4
  br label %w2
w2:
  br i1 %m2_v, label %w2s, label %w3
w2s:
  %ym2 = mul i64 %m2_64, %N64
  %yo2 = add i64 %ym2, %n_c64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo2
  store float %f2, ptr addrspace(1) %py2, align 4
  br label %w3
w3:
  br i1 %m3_v, label %w3s, label %w4
w3s:
  %ym3 = mul i64 %m3_64, %N64
  %yo3 = add i64 %ym3, %n_c64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo3
  store float %f3, ptr addrspace(1) %py3, align 4
  br label %w4
w4:
  br i1 %m4_v, label %w4s, label %w5
w4s:
  %ym4 = mul i64 %m4_64, %N64
  %yo4 = add i64 %ym4, %n_c64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo4
  store float %f4, ptr addrspace(1) %py4, align 4
  br label %w5
w5:
  br i1 %m5_v, label %w5s, label %w6
w5s:
  %ym5 = mul i64 %m5_64, %N64
  %yo5 = add i64 %ym5, %n_c64
  %py5 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo5
  store float %f5, ptr addrspace(1) %py5, align 4
  br label %w6
w6:
  br i1 %m6_v, label %w6s, label %w7
w6s:
  %ym6 = mul i64 %m6_64, %N64
  %yo6 = add i64 %ym6, %n_c64
  %py6 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo6
  store float %f6, ptr addrspace(1) %py6, align 4
  br label %w7
w7:
  br i1 %m7_v, label %w7s, label %exit
w7s:
  %ym7 = mul i64 %m7_64, %N64
  %yo7 = add i64 %ym7, %n_c64
  %py7 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo7
  store float %f7, ptr addrspace(1) %py7, align 4
  br label %exit

exit:
  ret void
}

; ---------- 12. High-Occupancy 2xM-Tile RDNA 3.5 INT8 WMMA Q8_0 GEMM (32M x 64N/WG, <=96 VGPRs!) ----------
; Grid: ceil(N/64) * ceil(M/32) * 128, WG: 128 (4 waves/WG, each Wave32 computes 32M x 16N!)
; Hoists ALL x_row & x_sc base pointers outside k_loop + keeps VGPRs <= 96 for 2x occupancy + fills 40 CUs on N=260!
define internal <8 x float> @wmma_q8_step_fast(
    <8 x float> %fin, <4 x i32> %xa0, <4 x i32> %xa1, <4 x i32> %wb0, <4 x i32> %wb1,
    float %wd, i64 %b64,
    ptr addrspace(1) %pxs0, ptr addrspace(1) %pxs1, ptr addrspace(1) %pxs2, ptr addrspace(1) %pxs3,
    ptr addrspace(1) %pxs4, ptr addrspace(1) %pxs5, ptr addrspace(1) %pxs6, ptr addrspace(1) %pxs7) alwaysinline {
  %a0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0, i1 true, <4 x i32> %wb0, <8 x i32> zeroinitializer, i1 false)
  %a1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1, i1 true, <4 x i32> %wb1, <8 x i32> %a0, i1 false)
  %df = sitofp <8 x i32> %a1 to <8 x float>

  %ps0 = getelementptr inbounds float, ptr addrspace(1) %pxs0, i64 %b64
  %xs0 = load float, ptr addrspace(1) %ps0, align 4
  %sc0 = fmul float %wd, %xs0
  %d0  = extractelement <8 x float> %df, i32 0
  %i0  = extractelement <8 x float> %fin, i32 0
  %f0  = call float @llvm.fma.f32(float %d0, float %sc0, float %i0)

  %ps1 = getelementptr inbounds float, ptr addrspace(1) %pxs1, i64 %b64
  %xs1 = load float, ptr addrspace(1) %ps1, align 4
  %sc1 = fmul float %wd, %xs1
  %d1  = extractelement <8 x float> %df, i32 1
  %i1  = extractelement <8 x float> %fin, i32 1
  %f1  = call float @llvm.fma.f32(float %d1, float %sc1, float %i1)

  %ps2 = getelementptr inbounds float, ptr addrspace(1) %pxs2, i64 %b64
  %xs2 = load float, ptr addrspace(1) %ps2, align 4
  %sc2 = fmul float %wd, %xs2
  %d2  = extractelement <8 x float> %df, i32 2
  %i2  = extractelement <8 x float> %fin, i32 2
  %f2  = call float @llvm.fma.f32(float %d2, float %sc2, float %i2)

  %ps3 = getelementptr inbounds float, ptr addrspace(1) %pxs3, i64 %b64
  %xs3 = load float, ptr addrspace(1) %ps3, align 4
  %sc3 = fmul float %wd, %xs3
  %d3  = extractelement <8 x float> %df, i32 3
  %i3  = extractelement <8 x float> %fin, i32 3
  %f3  = call float @llvm.fma.f32(float %d3, float %sc3, float %i3)

  %ps4 = getelementptr inbounds float, ptr addrspace(1) %pxs4, i64 %b64
  %xs4 = load float, ptr addrspace(1) %ps4, align 4
  %sc4 = fmul float %wd, %xs4
  %d4  = extractelement <8 x float> %df, i32 4
  %i4  = extractelement <8 x float> %fin, i32 4
  %f4  = call float @llvm.fma.f32(float %d4, float %sc4, float %i4)

  %ps5 = getelementptr inbounds float, ptr addrspace(1) %pxs5, i64 %b64
  %xs5 = load float, ptr addrspace(1) %ps5, align 4
  %sc5 = fmul float %wd, %xs5
  %d5  = extractelement <8 x float> %df, i32 5
  %i5  = extractelement <8 x float> %fin, i32 5
  %f5  = call float @llvm.fma.f32(float %d5, float %sc5, float %i5)

  %ps6 = getelementptr inbounds float, ptr addrspace(1) %pxs6, i64 %b64
  %xs6 = load float, ptr addrspace(1) %ps6, align 4
  %sc6 = fmul float %wd, %xs6
  %d6  = extractelement <8 x float> %df, i32 6
  %i6  = extractelement <8 x float> %fin, i32 6
  %f6  = call float @llvm.fma.f32(float %d6, float %sc6, float %i6)

  %ps7 = getelementptr inbounds float, ptr addrspace(1) %pxs7, i64 %b64
  %xs7 = load float, ptr addrspace(1) %ps7, align 4
  %sc7 = fmul float %wd, %xs7
  %d7  = extractelement <8 x float> %df, i32 7
  %i7  = extractelement <8 x float> %fin, i32 7
  %f7  = call float @llvm.fma.f32(float %d7, float %sc7, float %i7)

  %o0 = insertelement <8 x float> undef, float %f0, i32 0
  %o1 = insertelement <8 x float> %o0, float %f1, i32 1
  %o2 = insertelement <8 x float> %o1, float %f2, i32 2
  %o3 = insertelement <8 x float> %o2, float %f3, i32 3
  %o4 = insertelement <8 x float> %o3, float %f4, i32 4
  %o5 = insertelement <8 x float> %o4, float %f5, i32 5
  %o6 = insertelement <8 x float> %o5, float %f6, i32 6
  %o7 = insertelement <8 x float> %o6, float %f7, i32 7
  ret <8 x float> %o7
}

define internal void @wmma_store_subtile_dual(
    <8 x float> %fv, ptr addrspace(1) %y_f32, ptr addrspace(1) %y_f16,
    i32 %m_sub, i32 %half, i32 %M, i64 %n_c64, i64 %N64) alwaysinline {
entry:
  %has_h = icmp ne ptr addrspace(1) %y_f16, null
  br label %sloop
sloop:
  %i  = phi i32 [ 0, %entry ], [ %in, %snext ]
  %ci = icmp ult i32 %i, 8
  br i1 %ci, label %sbody, label %done
sbody:
  %i2  = shl i32 %i, 1
  %mr0 = add i32 %m_sub, %half
  %mr  = add i32 %mr0, %i2
  %ok  = icmp ult i32 %mr, %M
  br i1 %ok, label %swr, label %snext
swr:
  %mr64 = zext i32 %mr to i64
  %ym   = mul i64 %mr64, %N64
  %yo   = add i64 %ym, %n_c64
  %py   = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo
  %val  = extractelement <8 x float> %fv, i32 %i
  store float %val, ptr addrspace(1) %py, align 4
  br i1 %has_h, label %swrh, label %snext
swrh:
  %vh   = fptrunc float %val to half
  %pyh  = getelementptr inbounds half, ptr addrspace(1) %y_f16, i64 %yo
  store half %vh, ptr addrspace(1) %pyh, align 2
  br label %snext
snext:
  %in = add i32 %i, 1
  br label %sloop
done:
  ret void
}

define internal void @wmma_store_subtile(
    <8 x float> %fv, ptr addrspace(1) %y_f32,
    i32 %m_sub, i32 %half, i32 %M, i64 %n_c64, i64 %N64) alwaysinline {
  call void @wmma_store_subtile_dual(<8 x float> %fv, ptr addrspace(1) %y_f32, ptr addrspace(1) null, i32 %m_sub, i32 %half, i32 %M, i64 %n_c64, i64 %N64)
  ret void
}


; ---------- 13. 2D LDS-Tiled 128M x 128N RDNA 3.5 INT8 WMMA Q8_0 GEMM (CUTS W+X TRAFFIC 3.2x!) ----------
; Grid: ceil(N/128) * ceil(M/128) * 256, WG: 256 (8 Wave32s in 4M x 2N = 32M x 64N per wave!)
; Threads 0..127 load 128 rows of W -> lds_w (4.5 KiB); Threads 128..255 load 128 rows of X -> lds_x (4.5 KiB)!
; 16 hardware v_wmma_i32_16x16x16_iu8 instructions per wave per K=32 step (ZERO global x_sc loads in loop!)
define internal void @wg_barrier_gemv() alwaysinline {
  call void @llvm.amdgcn.sched.barrier(i32 0)
  call void asm sideeffect "s_waitcnt lgkmcnt(0)\0As_barrier", "~{memory}"()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  ret void
}

define internal <8 x float> @wmma_lds_scale_acc_vec(
    <8 x float> %fin, <4 x i32> %xa0, <4 x i32> %xa1, <4 x i32> %wb0, <4 x i32> %wb1,
    float %wd, <8 x float> %xsc8) alwaysinline {
entry:
  %a0  = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0, i1 true, <4 x i32> %wb0, <8 x i32> zeroinitializer, i1 false)
  %a1  = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1, i1 true, <4 x i32> %wb1, <8 x i32> %a0, i1 false)
  %df  = sitofp <8 x i32> %a1 to <8 x float>
  %w0  = insertelement <8 x float> undef, float %wd, i32 0
  %w8  = shufflevector <8 x float> %w0, <8 x float> undef, <8 x i32> zeroinitializer
  %sc8 = fmul <8 x float> %w8, %xsc8
  %res = call <8 x float> @llvm.fma.v8f32(<8 x float> %df, <8 x float> %sc8, <8 x float> %fin)
  ret <8 x float> %res
}





define internal fastcc void @lds256_st_sub(
    <8 x float> %fv, ptr addrspace(1) %y, i32 %m_sub, i32 %half, i32 %M, i64 %nc64, i64 %LD64) alwaysinline {
  %r0 = add nuw i32 %m_sub, %half
  %mr0 = add nuw i32 %r0, 0
  %ok0 = icmp ult i32 %mr0, %M
  br i1 %ok0, label %wr0, label %nx0
wr0:
  %m64_0 = zext i32 %mr0 to i64
  %ym0 = mul nuw i64 %m64_0, %LD64
  %yo0 = add nuw i64 %ym0, %nc64
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yo0
  %vv0 = extractelement <8 x float> %fv, i32 0
  store float %vv0, ptr addrspace(1) %py0, align 4
  br label %nx0
nx0:
  %mr1 = add nuw i32 %r0, 2
  %ok1 = icmp ult i32 %mr1, %M
  br i1 %ok1, label %wr1, label %nx1
wr1:
  %m64_1 = zext i32 %mr1 to i64
  %ym1 = mul nuw i64 %m64_1, %LD64
  %yo1 = add nuw i64 %ym1, %nc64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yo1
  %vv1 = extractelement <8 x float> %fv, i32 1
  store float %vv1, ptr addrspace(1) %py1, align 4
  br label %nx1
nx1:
  %mr2 = add nuw i32 %r0, 4
  %ok2 = icmp ult i32 %mr2, %M
  br i1 %ok2, label %wr2, label %nx2
wr2:
  %m64_2 = zext i32 %mr2 to i64
  %ym2 = mul nuw i64 %m64_2, %LD64
  %yo2 = add nuw i64 %ym2, %nc64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yo2
  %vv2 = extractelement <8 x float> %fv, i32 2
  store float %vv2, ptr addrspace(1) %py2, align 4
  br label %nx2
nx2:
  %mr3 = add nuw i32 %r0, 6
  %ok3 = icmp ult i32 %mr3, %M
  br i1 %ok3, label %wr3, label %nx3
wr3:
  %m64_3 = zext i32 %mr3 to i64
  %ym3 = mul nuw i64 %m64_3, %LD64
  %yo3 = add nuw i64 %ym3, %nc64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yo3
  %vv3 = extractelement <8 x float> %fv, i32 3
  store float %vv3, ptr addrspace(1) %py3, align 4
  br label %nx3
nx3:
  %mr4 = add nuw i32 %r0, 8
  %ok4 = icmp ult i32 %mr4, %M
  br i1 %ok4, label %wr4, label %nx4
wr4:
  %m64_4 = zext i32 %mr4 to i64
  %ym4 = mul nuw i64 %m64_4, %LD64
  %yo4 = add nuw i64 %ym4, %nc64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yo4
  %vv4 = extractelement <8 x float> %fv, i32 4
  store float %vv4, ptr addrspace(1) %py4, align 4
  br label %nx4
nx4:
  %mr5 = add nuw i32 %r0, 10
  %ok5 = icmp ult i32 %mr5, %M
  br i1 %ok5, label %wr5, label %nx5
wr5:
  %m64_5 = zext i32 %mr5 to i64
  %ym5 = mul nuw i64 %m64_5, %LD64
  %yo5 = add nuw i64 %ym5, %nc64
  %py5 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yo5
  %vv5 = extractelement <8 x float> %fv, i32 5
  store float %vv5, ptr addrspace(1) %py5, align 4
  br label %nx5
nx5:
  %mr6 = add nuw i32 %r0, 12
  %ok6 = icmp ult i32 %mr6, %M
  br i1 %ok6, label %wr6, label %nx6
wr6:
  %m64_6 = zext i32 %mr6 to i64
  %ym6 = mul nuw i64 %m64_6, %LD64
  %yo6 = add nuw i64 %ym6, %nc64
  %py6 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yo6
  %vv6 = extractelement <8 x float> %fv, i32 6
  store float %vv6, ptr addrspace(1) %py6, align 4
  br label %nx6
nx6:
  %mr7 = add nuw i32 %r0, 14
  %ok7 = icmp ult i32 %mr7, %M
  br i1 %ok7, label %wr7, label %nx7
wr7:
  %m64_7 = zext i32 %mr7 to i64
  %ym7 = mul nuw i64 %m64_7, %LD64
  %yo7 = add nuw i64 %ym7, %nc64
  %py7 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yo7
  %vv7 = extractelement <8 x float> %fv, i32 7
  store float %vv7, ptr addrspace(1) %py7, align 4
  br label %nx7
nx7:
  ret void
}

; v2.9.0 Wave Q7D: 64M x 128N x K=32 4-Wave DB XOR-Swizzled Q8xQ8->FP16-WMMA (WG=128, 24 KB LDS!)
; Reads 1B/elem Q8_0 X (half DRAM BW of FP16!) + 48 WGs on M=1536,N=256 (100% CU saturation!) + 0 scale VALUs!
define amdgpu_kernel void @gemm_q8_0_wmma_lds256_w32(
    ptr addrspace(1) noalias readonly %w_q8,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias writeonly %y_f32,
    i32 %N, i32 %K, i32 %M, i32 %out_ld) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x() ; 0..127
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5                      ; 0..3
  %lane  = and i32 %tid, 31
  %col   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4

  %N_t128  = add nuw i32 %N, 127
  %n_wgx   = lshr i32 %N_t128, 7
  %M_t64   = add nuw i32 %M, 63
  %m_tiles = lshr i32 %M_t64, 6
  %grp_sz  = shl nuw i32 %n_wgx, 3
  %grp_id  = udiv i32 %gid, %grp_sz
  %grp_rm  = urem i32 %gid, %grp_sz
  %m_base  = shl nuw i32 %grp_id, 3
  %m_left  = sub nuw i32 %m_tiles, %m_base
  %lt8     = icmp ult i32 %m_left, 8
  %m_in_g  = select i1 %lt8, i32 %m_left, i32 8
  %n_wg    = udiv i32 %grp_rm, %m_in_g
  %m_off   = urem i32 %grp_rm, %m_in_g
  %m_tile  = add nuw i32 %m_base, %m_off
  %m_wg    = shl nuw i32 %m_tile, 6
  %n_wg128 = shl nuw i32 %n_wg, 7

  %nblk    = lshr i32 %K, 5
  %nblk64  = zext i32 %nblk to i64
  %K64     = zext i32 %K to i64
  %LD64    = zext i32 %out_ld to i64
  %row_b   = mul nuw i64 %nblk64, 34
  %Nm1     = sub nuw i32 %N, 1
  %Mm1     = sub nuw i32 %M, 1

  ; W cooperative loader: 128T -> 1 row/thread into @qx_b[buf][tid][0..3]
  %wr_raw  = add nuw i32 %n_wg128, %tid
  %wr_ok   = icmp ult i32 %wr_raw, %N
  %wr_cl   = select i1 %wr_ok, i32 %wr_raw, i32 %Nm1
  %wr_64   = zext i32 %wr_cl to i64
  %w_off   = mul nuw i64 %wr_64, %row_b
  %pw_row  = getelementptr inbounds i8, ptr addrspace(1) %w_q8, i64 %w_off
  %w_sw0   = lshr i32 %tid, 1
  %w_sw    = and i32 %w_sw0, 3
  %ws0     = xor i32 0, %w_sw
  %ws1     = xor i32 1, %w_sw
  %ws2     = xor i32 2, %w_sw
  %ws3     = xor i32 3, %w_sw

  ; X cooperative loader: 128T -> 64 rows x 2 halves into @lds_hcu_x[buf][x_row][xsc0..xsc1]
  %x_row   = lshr i32 %tid, 1 ; 0..63
  %x_hlf   = and i32 %tid, 1  ; 0 or 1
  %xr_raw  = add nuw i32 %m_wg, %x_row
  %xr_ok   = icmp ult i32 %xr_raw, %M
  %xr_cl   = select i1 %xr_ok, i32 %xr_raw, i32 %Mm1
  %xr_64   = zext i32 %xr_cl to i64
  %xh16    = shl nuw i32 %x_hlf, 4
  %xh16_64 = zext i32 %xh16 to i64
  %x_ro    = mul nuw i64 %xr_64, %K64
  %x_off   = add nuw i64 %x_ro, %xh16_64
  %px_row  = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x_off
  %xs_off  = mul nuw i64 %xr_64, %nblk64
  %pxs_row = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs_off
  %x_sw0   = lshr i32 %x_row, 1
  %x_sw    = and i32 %x_sw0, 3
  %xc0b    = shl nuw i32 %x_hlf, 1
  %xc1b    = or i32 %xc0b, 1
  %xsc0    = xor i32 %xc0b, %x_sw
  %xsc1    = xor i32 %xc1b, %x_sw

  ; Wave subtile coordinates: 2M x 2N -> 32M x 64N = 2M x 4N = 8 accumulators!
  %mw      = lshr i32 %wave, 1
  %nw      = and i32 %wave, 1
  %ml_base = shl nuw i32 %mw, 5
  %nl_base = shl nuw i32 %nw, 6
  %ml_a    = add nuw i32 %ml_base, %col
  %ml_b    = add nuw i32 %ml_a, 16
  %nl0     = add nuw i32 %nl_base, %col
  %nl1     = add nuw i32 %nl0, 16
  %nl2     = add nuw i32 %nl0, 32
  %nl3     = add nuw i32 %nl0, 48
  %c_sw0   = lshr i32 %col, 1
  %c_sw    = and i32 %c_sw0, 3
  %kc0     = xor i32 0, %c_sw
  %kc1     = xor i32 1, %c_sw
  %kc2     = xor i32 2, %c_sw
  %kc3     = xor i32 3, %c_sw

  ; Prologue: load blk=0 into buf=0
  %pdh   = load half, ptr addrspace(1) %pw_row, align 2
  %ppq0  = getelementptr inbounds i8, ptr addrspace(1) %pw_row, i64 2
  %ppq1  = getelementptr inbounds i8, ptr addrspace(1) %pw_row, i64 18
  %pwq0  = load <4 x i32>, ptr addrspace(1) %ppq0, align 2
  %pwq1  = load <4 x i32>, ptr addrspace(1) %ppq1, align 2
  %pxs_f = load float, ptr addrspace(1) %pxs_row, align 4
  %pxq   = load <4 x i32>, ptr addrspace(1) %px_row, align 16

  %wsc2a = insertelement <2 x half> undef, half %pdh, i32 0
  %wsc2  = shufflevector <2 x half> %wsc2a, <2 x half> undef, <2 x i32> zeroinitializer
  %pw0 = extractelement <4 x i32> %pwq0, i32 0
  %pw1 = extractelement <4 x i32> %pwq0, i32 1
  %pw2 = extractelement <4 x i32> %pwq0, i32 2
  %pw3 = extractelement <4 x i32> %pwq0, i32 3
  %pw4 = extractelement <4 x i32> %pwq1, i32 0
  %pw5 = extractelement <4 x i32> %pwq1, i32 1
  %pw6 = extractelement <4 x i32> %pwq1, i32 2
  %pw7 = extractelement <4 x i32> %pwq1, i32 3
  %pwh0 = call fastcc <8 x half> @q8xf16_deq8(i32 %pw0, i32 %pw1, <2 x half> %wsc2)
  %pwh1 = call fastcc <8 x half> @q8xf16_deq8(i32 %pw2, i32 %pw3, <2 x half> %wsc2)
  %pwh2 = call fastcc <8 x half> @q8xf16_deq8(i32 %pw4, i32 %pw5, <2 x half> %wsc2)
  %pwh3 = call fastcc <8 x half> @q8xf16_deq8(i32 %pw6, i32 %pw7, <2 x half> %wsc2)
  %lb0_p = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_b, i32 0, i32 %tid, i32 %ws0
  %lb1_p = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_b, i32 0, i32 %tid, i32 %ws1
  %lb2_p = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_b, i32 0, i32 %tid, i32 %ws2
  %lb3_p = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_b, i32 0, i32 %tid, i32 %ws3
  store <8 x half> %pwh0, ptr addrspace(3) %lb0_p, align 16
  store <8 x half> %pwh1, ptr addrspace(3) %lb1_p, align 16
  store <8 x half> %pwh2, ptr addrspace(3) %lb2_p, align 16
  store <8 x half> %pwh3, ptr addrspace(3) %lb3_p, align 16

  %pxs_h = fptrunc float %pxs_f to half
  %xsc2a = insertelement <2 x half> undef, half %pxs_h, i32 0
  %xsc2  = shufflevector <2 x half> %xsc2a, <2 x half> undef, <2 x i32> zeroinitializer
  %px0 = extractelement <4 x i32> %pxq, i32 0
  %px1 = extractelement <4 x i32> %pxq, i32 1
  %px2 = extractelement <4 x i32> %pxq, i32 2
  %px3 = extractelement <4 x i32> %pxq, i32 3
  %pxh0 = call fastcc <8 x half> @q8xf16_deq8(i32 %px0, i32 %px1, <2 x half> %xsc2)
  %pxh1 = call fastcc <8 x half> @q8xf16_deq8(i32 %px2, i32 %px3, <2 x half> %xsc2)
  %la0_p = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_x, i32 0, i32 0, i32 %x_row, i32 %xsc0
  %la1_p = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_x, i32 0, i32 0, i32 %x_row, i32 %xsc1
  store <8 x half> %pxh0, ptr addrspace(3) %la0_p, align 16
  store <8 x half> %pxh1, ptr addrspace(3) %la1_p, align 16
  call void @wg_barrier_gemv()
  br label %k_loop

k_loop:
  %b   = phi i32 [ 0, %entry ], [ %b_n, %k_done ]
  %c00 = phi <8 x float> [ zeroinitializer, %entry ], [ %c00_1, %k_done ]
  %c10 = phi <8 x float> [ zeroinitializer, %entry ], [ %c10_1, %k_done ]
  %c01 = phi <8 x float> [ zeroinitializer, %entry ], [ %c01_1, %k_done ]
  %c11 = phi <8 x float> [ zeroinitializer, %entry ], [ %c11_1, %k_done ]
  %c02 = phi <8 x float> [ zeroinitializer, %entry ], [ %c02_1, %k_done ]
  %c12 = phi <8 x float> [ zeroinitializer, %entry ], [ %c12_1, %k_done ]
  %c03 = phi <8 x float> [ zeroinitializer, %entry ], [ %c03_1, %k_done ]
  %c13 = phi <8 x float> [ zeroinitializer, %entry ], [ %c13_1, %k_done ]
  %ck  = icmp ult i32 %b, %nblk
  br i1 %ck, label %k_comp, label %store_out

k_comp:
  %buf    = and i32 %b, 1
  %nxt    = xor i32 %buf, 1
  %b_n    = add nuw i32 %b, 1
  %has_nx = icmp ult i32 %b_n, %nblk
  br i1 %has_nx, label %pf_nx, label %do_wmma

pf_nx:
  %bn64  = zext i32 %b_n to i64
  %z_pf = and i32 %b_n, 65536
  %z_pf64 = zext i32 %z_pf to i64
  %wb_o0 = mul nuw i64 %bn64, 34
  %wb_o  = add nuw i64 %wb_o0, %z_pf64
  %pw_n  = getelementptr inbounds i8, ptr addrspace(1) %pw_row, i64 %wb_o
  %pf_dh = load half, ptr addrspace(1) %pw_n, align 2
  %pq0_n = getelementptr inbounds i8, ptr addrspace(1) %pw_n, i64 2
  %pq1_n = getelementptr inbounds i8, ptr addrspace(1) %pw_n, i64 18
  %pf_w0 = load <4 x i32>, ptr addrspace(1) %pq0_n, align 2
  %pf_w1 = load <4 x i32>, ptr addrspace(1) %pq1_n, align 2
  %xb_o  = shl nuw i64 %bn64, 5
  %px_n  = getelementptr inbounds i8, ptr addrspace(1) %px_row, i64 %xb_o
  %pf_xq = load <4 x i32>, ptr addrspace(1) %px_n, align 16
  %pxs_n = getelementptr inbounds float, ptr addrspace(1) %pxs_row, i64 %bn64
  %pf_xs = load float, ptr addrspace(1) %pxs_n, align 4
  br label %do_wmma

do_wmma:
  %dh_p = phi half      [ undef, %k_comp ], [ %pf_dh, %pf_nx ]
  %w0_p = phi <4 x i32> [ undef, %k_comp ], [ %pf_w0, %pf_nx ]
  %w1_p = phi <4 x i32> [ undef, %k_comp ], [ %pf_w1, %pf_nx ]
  %xq_p = phi <4 x i32> [ undef, %k_comp ], [ %pf_xq, %pf_nx ]
  %xs_p = phi float     [ undef, %k_comp ], [ %pf_xs, %pf_nx ]
  call void @llvm.amdgcn.sched.barrier(i32 0)

  ; Anti-LICM + serialized wb loads (saves ~60 VGPRs -> <= 192 VGPRs -> 2 WGs/WGP!)
  %z0    = and i32 %b, 65536
  %mla_b = or i32 %ml_a, %z0
  %mlb_b = or i32 %ml_b, %z0
  %nl0_b = or i32 %nl0,  %z0
  %nl1_b = or i32 %nl1,  %z0
  %nl2_b = or i32 %nl2,  %z0
  %nl3_b = or i32 %nl3,  %z0
  %kc0_b = or i32 %kc0,  %z0
  %kc1_b = or i32 %kc1,  %z0
  %kc2_b = or i32 %kc2,  %z0
  %kc3_b = or i32 %kc3,  %z0

  ; K-half 0 (cols 0..15): 8 pure FP16 WMMAs!
  %xa0   = call fastcc <16 x half> @hcu_ld_x16(i32 %buf, i32 %mla_b, i32 %kc0_b, i32 %kc1_b)
  %xb0   = call fastcc <16 x half> @hcu_ld_x16(i32 %buf, i32 %mlb_b, i32 %kc0_b, i32 %kc1_b)
  %wb00  = call fastcc <16 x half> @q8xf16_ldb(i32 %nl0_b, i32 %kc0_b, i32 %kc1_b)
  %c00_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0, <16 x half> %wb00, <8 x float> %c00)
  %c10_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xb0, <16 x half> %wb00, <8 x float> %c10)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %wb10  = call fastcc <16 x half> @q8xf16_ldb(i32 %nl1_b, i32 %kc0_b, i32 %kc1_b)
  %c01_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0, <16 x half> %wb10, <8 x float> %c01)
  %c11_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xb0, <16 x half> %wb10, <8 x float> %c11)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %wb20  = call fastcc <16 x half> @q8xf16_ldb(i32 %nl2_b, i32 %kc0_b, i32 %kc1_b)
  %c02_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0, <16 x half> %wb20, <8 x float> %c02)
  %c12_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xb0, <16 x half> %wb20, <8 x float> %c12)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %wb30  = call fastcc <16 x half> @q8xf16_ldb(i32 %nl3_b, i32 %kc0_b, i32 %kc1_b)
  %c03_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0, <16 x half> %wb30, <8 x float> %c03)
  %c13_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xb0, <16 x half> %wb30, <8 x float> %c13)
  call void @llvm.amdgcn.sched.barrier(i32 0)

  ; K-half 1 (cols 16..31): 8 pure FP16 WMMAs!
  %xa1   = call fastcc <16 x half> @hcu_ld_x16(i32 %buf, i32 %mla_b, i32 %kc2_b, i32 %kc3_b)
  %xb1   = call fastcc <16 x half> @hcu_ld_x16(i32 %buf, i32 %mlb_b, i32 %kc2_b, i32 %kc3_b)
  %wb01  = call fastcc <16 x half> @q8xf16_ldb(i32 %nl0_b, i32 %kc2_b, i32 %kc3_b)
  %c00_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1, <16 x half> %wb01, <8 x float> %c00_0)
  %c10_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xb1, <16 x half> %wb01, <8 x float> %c10_0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %wb11  = call fastcc <16 x half> @q8xf16_ldb(i32 %nl1_b, i32 %kc2_b, i32 %kc3_b)
  %c01_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1, <16 x half> %wb11, <8 x float> %c01_0)
  %c11_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xb1, <16 x half> %wb11, <8 x float> %c11_0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %wb21  = call fastcc <16 x half> @q8xf16_ldb(i32 %nl2_b, i32 %kc2_b, i32 %kc3_b)
  %c02_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1, <16 x half> %wb21, <8 x float> %c02_0)
  %c12_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xb1, <16 x half> %wb21, <8 x float> %c12_0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %wb31  = call fastcc <16 x half> @q8xf16_ldb(i32 %nl3_b, i32 %kc2_b, i32 %kc3_b)
  %c03_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1, <16 x half> %wb31, <8 x float> %c03_0)
  %c13_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xb1, <16 x half> %wb31, <8 x float> %c13_0)
  call void @llvm.amdgcn.sched.barrier(i32 0)

  br i1 %has_nx, label %st_nx, label %k_done

st_nx:
  %nwsc2a = insertelement <2 x half> undef, half %dh_p, i32 0
  %nwsc2  = shufflevector <2 x half> %nwsc2a, <2 x half> undef, <2 x i32> zeroinitializer
  %nw0 = extractelement <4 x i32> %w0_p, i32 0
  %nw1 = extractelement <4 x i32> %w0_p, i32 1
  %nw2 = extractelement <4 x i32> %w0_p, i32 2
  %nw3 = extractelement <4 x i32> %w0_p, i32 3
  %nw4 = extractelement <4 x i32> %w1_p, i32 0
  %nw5 = extractelement <4 x i32> %w1_p, i32 1
  %nw6 = extractelement <4 x i32> %w1_p, i32 2
  %nw7 = extractelement <4 x i32> %w1_p, i32 3
  %nwh0 = call fastcc <8 x half> @q8xf16_deq8(i32 %nw0, i32 %nw1, <2 x half> %nwsc2)
  %nwh1 = call fastcc <8 x half> @q8xf16_deq8(i32 %nw2, i32 %nw3, <2 x half> %nwsc2)
  %nwh2 = call fastcc <8 x half> @q8xf16_deq8(i32 %nw4, i32 %nw5, <2 x half> %nwsc2)
  %nwh3 = call fastcc <8 x half> @q8xf16_deq8(i32 %nw6, i32 %nw7, <2 x half> %nwsc2)
  %nxs_h = fptrunc float %xs_p to half
  %nxsc2a = insertelement <2 x half> undef, half %nxs_h, i32 0
  %nxsc2  = shufflevector <2 x half> %nxsc2a, <2 x half> undef, <2 x i32> zeroinitializer
  %nx0 = extractelement <4 x i32> %xq_p, i32 0
  %nx1 = extractelement <4 x i32> %xq_p, i32 1
  %nx2 = extractelement <4 x i32> %xq_p, i32 2
  %nx3 = extractelement <4 x i32> %xq_p, i32 3
  %nxh0 = call fastcc <8 x half> @q8xf16_deq8(i32 %nx0, i32 %nx1, <2 x half> %nxsc2)
  %nxh1 = call fastcc <8 x half> @q8xf16_deq8(i32 %nx2, i32 %nx3, <2 x half> %nxsc2)
  call void @wg_barrier_gemv()
  %lb0_n = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_b, i32 0, i32 %tid, i32 %ws0
  %lb1_n = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_b, i32 0, i32 %tid, i32 %ws1
  %lb2_n = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_b, i32 0, i32 %tid, i32 %ws2
  %lb3_n = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_b, i32 0, i32 %tid, i32 %ws3
  store <8 x half> %nwh0, ptr addrspace(3) %lb0_n, align 16
  store <8 x half> %nwh1, ptr addrspace(3) %lb1_n, align 16
  store <8 x half> %nwh2, ptr addrspace(3) %lb2_n, align 16
  store <8 x half> %nwh3, ptr addrspace(3) %lb3_n, align 16
  %la0_n = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_x, i32 0, i32 %nxt, i32 %x_row, i32 %xsc0
  %la1_n = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_x, i32 0, i32 %nxt, i32 %x_row, i32 %xsc1
  store <8 x half> %nxh0, ptr addrspace(3) %la0_n, align 16
  store <8 x half> %nxh1, ptr addrspace(3) %la1_n, align 16
  call void @wg_barrier_gemv()
  br label %k_done

k_done:
  br label %k_loop

store_out:
  call void @wg_barrier_gemv()
  %m_g0  = add nuw i32 %m_wg, %ml_base
  %elds  = getelementptr inbounds [128 x <8 x float>], ptr addrspace(3) @qx_b, i32 0, i32 %tid
  %t8    = shl nuw i32 %tid, 3
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br label %ep_c
ep_c:
  %ec  = phi i32 [ 0, %store_out ], [ %ec_n, %ep_cn ]
  %c1  = icmp eq i32 %ec, 1
  %v1  = select i1 %c1, <8 x float> %c10, <8 x float> %c00
  %c2  = icmp eq i32 %ec, 2
  %v2  = select i1 %c2, <8 x float> %c01, <8 x float> %v1
  %c3  = icmp eq i32 %ec, 3
  %v3  = select i1 %c3, <8 x float> %c11, <8 x float> %v2
  %c4  = icmp eq i32 %ec, 4
  %v4  = select i1 %c4, <8 x float> %c02, <8 x float> %v3
  %c5  = icmp eq i32 %ec, 5
  %v5  = select i1 %c5, <8 x float> %c12, <8 x float> %v4
  %c6  = icmp eq i32 %ec, 6
  %v6  = select i1 %c6, <8 x float> %c03, <8 x float> %v5
  %c7  = icmp eq i32 %ec, 7
  %ov8 = select i1 %c7, <8 x float> %c13, <8 x float> %v6
  %ni  = lshr i32 %ec, 1
  %mi  = and i32 %ec, 1
  %n_s = shl nuw i32 %ni, 4
  %nlc = add nuw i32 %nl0, %n_s
  %ngc = add nuw i32 %n_wg128, %nlc
  %okn = icmp ult i32 %ngc, %N
  br i1 %okn, label %ep_st, label %ep_cn
ep_st:
  store <8 x float> %ov8, ptr addrspace(3) %elds, align 16
  %m16 = shl nuw i32 %mi, 4
  %mgc = add nuw i32 %m_g0, %m16
  %r0c = add nuw i32 %mgc, %half
  %ng6 = zext i32 %ngc to i64
  br label %ep_i
ep_i:
  %ei  = phi i32 [ 0, %ep_st ], [ %ei_n, %ep_in ]
  %i2  = shl nuw i32 %ei, 1
  %mr  = add nuw i32 %r0c, %i2
  %okm = icmp ult i32 %mr, %M
  br i1 %okm, label %ep_wr, label %ep_in
ep_wr:
  %li  = add nuw i32 %t8, %ei
  %pe  = getelementptr inbounds [1024 x float], ptr addrspace(3) @qx_b, i32 0, i32 %li
  %vv  = load float, ptr addrspace(3) %pe, align 4
  %m64 = zext i32 %mr to i64
  %ym  = mul nuw i64 %m64, %LD64
  %yo  = add nuw i64 %ym, %ng6
  %py  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo
  store float %vv, ptr addrspace(1) %py, align 4
  br label %ep_in
ep_in:
  %ei_n = add nuw i32 %ei, 1
  %cei  = icmp ult i32 %ei_n, 8
  br i1 %cei, label %ep_i, label %ep_cn, !llvm.loop !0
ep_cn:
  %ec_n = add nuw i32 %ec, 1
  %cec  = icmp ult i32 %ec_n, 8
  br i1 %cec, label %ep_c, label %exit, !llvm.loop !0
exit:
  ret void
}


; Exp W1-1: Dedicated 4-row HC inject sudot4 kernel (replaces 12 wasted 128x128 WGs in lds256!)
; Grid: M * 128, WG = 128 (4 waves/WG = 4 inject rows sharing X[m] in L1!)
define amdgpu_kernel void @gemm_q8_0_hc_inj4_w32(
    ptr addrspace(1) noalias readonly %w_q8_inj, ; [4, K/32] Q8_0 (rows 256..259)
    ptr addrspace(1) noalias readonly %x_i8,     ; [M, K] int8
    ptr addrspace(1) noalias readonly %x_sc,     ; [M, K/32] float
    ptr addrspace(1) noalias writeonly %lo_inj,  ; [M, out_ld] float
    i32 %K, i32 %out_ld, i32 %M) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %m    = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok   = icmp ult i32 %m, %M
  br i1 %ok, label %setup, label %exit
setup:
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %nblk = lshr i32 %K, 5
  %nblk64 = zext i32 %nblk to i64
  %K64  = zext i32 %K to i64
  %m64  = zext i32 %m to i64
  %w64  = zext i32 %wave to i64
  %row_b = mul i64 %nblk64, 34
  %w_off = mul i64 %w64, %row_b
  %w_row = getelementptr inbounds i8, ptr addrspace(1) %w_q8_inj, i64 %w_off
  %x_off = mul i64 %m64, %K64
  %x_row = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x_off
  %xs_off = mul i64 %m64, %nblk64
  %xs_row = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs_off
  br label %loop
loop:
  %b   = phi i32 [ %lane, %setup ], [ %bn, %body ]
  %acc = phi float [ 0.0, %setup ], [ %acc_n, %body ]
  %c   = icmp ult i32 %b, %nblk
  br i1 %c, label %body, label %reduce
body:
  %b64  = zext i32 %b to i64
  %wbo  = mul i64 %b64, 34
  %pw   = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %wbo
  %dh   = load half, ptr addrspace(1) %pw, align 2
  %df   = fpext half %dh to float
  %pq0  = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 2
  %pq1  = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 18
  %wq0  = load <4 x i32>, ptr addrspace(1) %pq0, align 2
  %wq1  = load <4 x i32>, ptr addrspace(1) %pq1, align 2
  %xo   = shl i64 %b64, 5
  %px0  = getelementptr inbounds i8, ptr addrspace(1) %x_row, i64 %xo
  %px1  = getelementptr inbounds i8, ptr addrspace(1) %px0, i64 16
  %xq0  = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xq1  = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %pxs  = getelementptr inbounds float, ptr addrspace(1) %xs_row, i64 %b64
  %xs   = load float, ptr addrspace(1) %pxs, align 4
  %w0 = extractelement <4 x i32> %wq0, i32 0
  %w1 = extractelement <4 x i32> %wq0, i32 1
  %w2 = extractelement <4 x i32> %wq0, i32 2
  %w3 = extractelement <4 x i32> %wq0, i32 3
  %x0 = extractelement <4 x i32> %xq0, i32 0
  %x1 = extractelement <4 x i32> %xq0, i32 1
  %x2 = extractelement <4 x i32> %xq0, i32 2
  %x3 = extractelement <4 x i32> %xq0, i32 3
  %w4 = extractelement <4 x i32> %wq1, i32 0
  %w5 = extractelement <4 x i32> %wq1, i32 1
  %w6 = extractelement <4 x i32> %wq1, i32 2
  %w7 = extractelement <4 x i32> %wq1, i32 3
  %x4 = extractelement <4 x i32> %xq1, i32 0
  %x5 = extractelement <4 x i32> %xq1, i32 1
  %x6 = extractelement <4 x i32> %xq1, i32 2
  %x7 = extractelement <4 x i32> %xq1, i32 3
  %s0 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w0, i1 true, i32 %x0, i32 0, i1 false)
  %s1 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w1, i1 true, i32 %x1, i32 %s0, i1 false)
  %s2 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w2, i1 true, i32 %x2, i32 %s1, i1 false)
  %s3 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w3, i1 true, i32 %x3, i32 %s2, i1 false)
  %s4 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w4, i1 true, i32 %x4, i32 %s3, i1 false)
  %s5 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w5, i1 true, i32 %x5, i32 %s4, i1 false)
  %s6 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w6, i1 true, i32 %x6, i32 %s5, i1 false)
  %d1 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w7, i1 true, i32 %x7, i32 %s6, i1 false)
  %df32 = sitofp i32 %d1 to float
  %sc   = fmul float %df, %xs
  %acc_n = call float @llvm.fma.f32(float %sc, float %df32, float %acc)
  %bn   = add i32 %b, 32
  br label %loop
reduce:
  %tot = call float @wave32_sum_f32(float %acc)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %st, label %exit
st:
  %ld64 = zext i32 %out_ld to i64
  %o0   = mul i64 %m64, %ld64
  %o1   = add i64 %o0, 256
  %o2   = add i64 %o1, %w64
  %po   = getelementptr inbounds float, ptr addrspace(1) %lo_inj, i64 %o2
  store float %tot, ptr addrspace(1) %po, align 4
  br label %exit
exit:
  ret void
}

; ---------- 13. BF16 WMMA Q8_0 Dense GEMM for B=2..16 Speculative Verify (Zero Quant Launch, Zero AL Loss!) ----------
; Grid: ((N + 127) / 128) * 128, WG = 128 (4 Wave32s; each wave computes 2 N-tiles = 32 output rows x B tokens!)
; Shares X FP32->BF16 conversion across both 16-row N-tiles!
define internal fastcc <16 x i16> @f32x16_to_bf16(ptr addrspace(1) %px) alwaysinline {
  %p0 = getelementptr inbounds float, ptr addrspace(1) %px, i64 0
  %p1 = getelementptr inbounds float, ptr addrspace(1) %px, i64 4
  %p2 = getelementptr inbounds float, ptr addrspace(1) %px, i64 8
  %p3 = getelementptr inbounds float, ptr addrspace(1) %px, i64 12
  %v0 = load <4 x float>, ptr addrspace(1) %p0, align 16
  %v1 = load <4 x float>, ptr addrspace(1) %p1, align 16
  %v2 = load <4 x float>, ptr addrspace(1) %p2, align 16
  %v3 = load <4 x float>, ptr addrspace(1) %p3, align 16
  %v01 = shufflevector <4 x float> %v0, <4 x float> %v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %v23 = shufflevector <4 x float> %v2, <4 x float> %v3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %v16 = shufflevector <8 x float> %v01, <8 x float> %v23, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %bi  = bitcast <16 x float> %v16 to <16 x i32>
  %rnd = add <16 x i32> %bi, <i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767>
  %sh  = lshr <16 x i32> %rnd, <i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16>
  %bf  = trunc <16 x i32> %sh to <16 x i16>
  ret <16 x i16> %bf
}

define internal fastcc <16 x i16> @q8x16_to_bf16(ptr addrspace(1) %pq, float %wd) alwaysinline {
  %q16 = load <16 x i8>, ptr addrspace(1) %pq, align 2
  %qi  = sext <16 x i8> %q16 to <16 x i32>
  %qf  = sitofp <16 x i32> %qi to <16 x float>
  %w0  = insertelement <16 x float> undef, float %wd, i32 0
  %wv  = shufflevector <16 x float> %w0, <16 x float> undef, <16 x i32> zeroinitializer
  %wf  = fmul <16 x float> %qf, %wv
  %bi  = bitcast <16 x float> %wf to <16 x i32>
  %rnd = add <16 x i32> %bi, <i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767>
  %sh  = lshr <16 x i32> %rnd, <i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16>
  %bf  = trunc <16 x i32> %sh to <16 x i16>
  ret <16 x i16> %bf
}


; ---------- 14. 2D LDS-Tiled 64M x 64N INT8 WMMA GEMM (Hyper-Connections hc_down N=260, B>=32!) ----------
; 4 Wave32s (WG=128) arranged 2M x 2N; each wave computes 32M x 32N = 4 WMMA subtiles!
; Cooperative LDS load: threads 0..63 load 64 rows of W; threads 64..127 load 64 rows of X + x_sc (4.5 KiB LDS!).
@lds_w64_b0 = internal addrspace(3) global [64 x <4 x i32>] undef, align 16
@lds_w64_b1 = internal addrspace(3) global [64 x <4 x i32>] undef, align 16
@lds_w64_sc = internal addrspace(3) global [64 x float] undef, align 16
@lds_x64_b0 = internal addrspace(3) global [64 x <4 x i32>] undef, align 16
@lds_x64_b1 = internal addrspace(3) global [64 x <4 x i32>] undef, align 16
@lds_x64_sc = internal addrspace(3) global [64 x float] undef, align 16

define internal <8 x float> @lds64_load_xsc8(i32 %ml_base_h) alwaysinline {
  %p0 = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_x64_sc, i32 0, i32 %ml_base_h
  %p1 = getelementptr inbounds float, ptr addrspace(3) %p0, i32 2
  %p2 = getelementptr inbounds float, ptr addrspace(3) %p0, i32 4
  %p3 = getelementptr inbounds float, ptr addrspace(3) %p0, i32 6
  %p4 = getelementptr inbounds float, ptr addrspace(3) %p0, i32 8
  %p5 = getelementptr inbounds float, ptr addrspace(3) %p0, i32 10
  %p6 = getelementptr inbounds float, ptr addrspace(3) %p0, i32 12
  %p7 = getelementptr inbounds float, ptr addrspace(3) %p0, i32 14
  %s0 = load float, ptr addrspace(3) %p0, align 4
  %s1 = load float, ptr addrspace(3) %p1, align 4
  %s2 = load float, ptr addrspace(3) %p2, align 4
  %s3 = load float, ptr addrspace(3) %p3, align 4
  %s4 = load float, ptr addrspace(3) %p4, align 4
  %s5 = load float, ptr addrspace(3) %p5, align 4
  %s6 = load float, ptr addrspace(3) %p6, align 4
  %s7 = load float, ptr addrspace(3) %p7, align 4
  %sv0 = insertelement <8 x float> undef, float %s0, i32 0
  %sv1 = insertelement <8 x float> %sv0,  float %s1, i32 1
  %sv2 = insertelement <8 x float> %sv1,  float %s2, i32 2
  %sv3 = insertelement <8 x float> %sv2,  float %s3, i32 3
  %sv4 = insertelement <8 x float> %sv3,  float %s4, i32 4
  %sv5 = insertelement <8 x float> %sv4,  float %s5, i32 5
  %sv6 = insertelement <8 x float> %sv5,  float %s6, i32 6
  %sv7 = insertelement <8 x float> %sv6,  float %s7, i32 7
  ret <8 x float> %sv7
}


; ---------- 15. Single-Dispatch FP16 WMMA MoE Router GEMM (Replaces 2,560 scalar launches with 40!) ----------
; Grid: ceil(N/64) * ceil(M/32) * 128, WG = 128 (4 waves; each wave computes 32M x 16N via v_wmma_f32_16x16x16_f16!)
define internal fastcc <16 x half> @f32x16_to_f16(ptr addrspace(1) %px) alwaysinline {
  %p0 = getelementptr inbounds float, ptr addrspace(1) %px, i64 0
  %p1 = getelementptr inbounds float, ptr addrspace(1) %px, i64 4
  %p2 = getelementptr inbounds float, ptr addrspace(1) %px, i64 8
  %p3 = getelementptr inbounds float, ptr addrspace(1) %px, i64 12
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
  %h16 = shufflevector <8 x half> %h01, <8 x half> %h23, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  ret <16 x half> %h16
}

; Exp P5b: Double-buffered LDS-Tiled 64M x 64N FP16 WMMA GEMM (Router & Vision! 4x less X BW & f32->f16 conv!)
; Grid: ceil(N/64) * ceil(M/64) * 128, WG = 128 (4 Wave32s, 2M x 2N -> 32M x 32N per wave)
; Padded [18 x half] stride (36 B = 9 banks, gcd(9,32)=1) -> ZERO LDS bank conflicts!

define internal <8 x half> @f32x8_to_f16(ptr addrspace(1) %p) alwaysinline {
  %p1 = getelementptr inbounds float, ptr addrspace(1) %p, i64 4
  %v0 = load <4 x float>, ptr addrspace(1) %p, align 16
  %v1 = load <4 x float>, ptr addrspace(1) %p1, align 16
  %h0 = fptrunc <4 x float> %v0 to <4 x half>
  %h1 = fptrunc <4 x float> %v1 to <4 x half>
  %h8 = shufflevector <4 x half> %h0, <4 x half> %h1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  ret <8 x half> %h8
}

define internal <16 x half> @lds_load_f16x16(ptr addrspace(3) %row_ptr) alwaysinline {
  %p1 = getelementptr inbounds half, ptr addrspace(3) %row_ptr, i32 8
  %h0 = load <8 x half>, ptr addrspace(3) %row_ptr, align 4
  %h1 = load <8 x half>, ptr addrspace(3) %p1, align 4
  %h16 = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  ret <16 x half> %h16
}

; v2.9.0 Wave Q8: 64M x 64N x K=32 4-Wave DB XOR-Swizzled FP16-WMMA + 8-Row L2 Swizzle (Router!)
; (gemm_f16_wmma_w32 merged into unified kernel)

; ---------- 16. v2.9.0 Wave Q7A: Fused FP16-Activation HC Up (Q8_0 [8192,256]) + Sigmoid + 4-Stream Mean WMMA! ----------
; 16 KB DB XOR-swizzled LDS (4 WGs/WGP!), ZERO per-32 scale VALUs, reads FP16 lo_f16 + FP16 xn_f16!
; Grid: (2048 / 64) * ceil(M / 64) * 128, WG = 128 (4 Wave32s, 2M x 2D -> 32M x 32D per wave)
@lds_hcu_x = internal addrspace(3) global [2 x [64 x [4 x <8 x half>]]] undef, align 16
@lds_hcu_w = internal addrspace(3) global [2 x [64 x [4 x <8 x half>]]] undef, align 16

define internal float @gemv_sigmoid_f32(float %x) alwaysinline {
  %nx = fneg float %x
  %e2 = fmul float %nx, 0x3FF7154760000000 ; log2(e) in exact FP32
  %ex = call float @llvm.exp2.f32(float %e2)
  %dn = fadd float 1.0, %ex
  %sg = call float @llvm.amdgcn.rcp.f32(float %dn)
  ret float %sg
}

define internal fastcc <16 x half> @hcu_ld_x16(i32 %buf, i32 %r, i32 %c0, i32 %c1) alwaysinline {
  %p0 = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_x, i32 0, i32 %buf, i32 %r, i32 %c0
  %p1 = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_x, i32 0, i32 %buf, i32 %r, i32 %c1
  %h0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %h1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r16 = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r16
}

define internal fastcc <16 x half> @hcu_ld_w16(i32 %buf, i32 %r, i32 %c0, i32 %c1) alwaysinline {
  %p0 = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_w, i32 0, i32 %buf, i32 %r, i32 %c0
  %p1 = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_w, i32 0, i32 %buf, i32 %r, i32 %c1
  %h0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %h1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r16 = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r16
}

define internal { <8 x float>, <8 x float> } @hcu_mix_accum_pair(
    <8 x float> %mix0, <8 x float> %mix1, <8 x float> %gate0, <8 x float> %gate1,
    ptr addrspace(1) %xn_i8, ptr addrspace(1) %xn_sc,
    i32 %m_base, i32 %half, i32 %Mm1, i64 %sd0) alwaysinline {
entry:
  %sd_blk = lshr i64 %sd0, 5
  %sd1    = add i64 %sd0, 16
  br label %loop
loop:
  ; 4-row VMEM burst (2 iterations x 4 rows -> issues 12 loads together, kills serialized byte-load stalls!)
  %e    = phi i32 [ 0, %entry ], [ %e_n, %loop ]
  %acc0 = phi <8 x float> [ %mix0, %entry ], [ %a0_3, %loop ]
  %acc1 = phi <8 x float> [ %mix1, %entry ], [ %a1_3, %loop ]
  %e_0  = add nuw i32 %e, 0
  %e_1  = add nuw i32 %e, 1
  %e_2  = add nuw i32 %e, 2
  %e_3  = add nuw i32 %e, 3
  %e2_0 = shl nuw i32 %e_0, 1
  %r_0  = add nuw i32 %m_base, %half
  %mr_0 = add nuw i32 %r_0, %e2_0
  %mr_1 = add nuw i32 %mr_0, 2
  %mr_2 = add nuw i32 %mr_0, 4
  %mr_3 = add nuw i32 %mr_0, 6
  %ok_0 = icmp ule i32 %mr_0, %Mm1
  %ok_1 = icmp ule i32 %mr_1, %Mm1
  %ok_2 = icmp ule i32 %mr_2, %Mm1
  %ok_3 = icmp ule i32 %mr_3, %Mm1
  %mc_0 = select i1 %ok_0, i32 %mr_0, i32 %Mm1
  %mc_1 = select i1 %ok_1, i32 %mr_1, i32 %Mm1
  %mc_2 = select i1 %ok_2, i32 %mr_2, i32 %Mm1
  %mc_3 = select i1 %ok_3, i32 %mr_3, i32 %Mm1
  %m6_0 = zext i32 %mc_0 to i64
  %m6_1 = zext i32 %mc_1 to i64
  %m6_2 = zext i32 %mc_2 to i64
  %m6_3 = zext i32 %mc_3 to i64
  %x8_0 = shl nuw i64 %m6_0, 13
  %x8_1 = shl nuw i64 %m6_1, 13
  %x8_2 = shl nuw i64 %m6_2, 13
  %x8_3 = shl nuw i64 %m6_3, 13
  %o0_0 = add nuw i64 %x8_0, %sd0
  %o1_0 = add nuw i64 %x8_0, %sd1
  %o0_1 = add nuw i64 %x8_1, %sd0
  %o1_1 = add nuw i64 %x8_1, %sd1
  %o0_2 = add nuw i64 %x8_2, %sd0
  %o1_2 = add nuw i64 %x8_2, %sd1
  %o0_3 = add nuw i64 %x8_3, %sd0
  %o1_3 = add nuw i64 %x8_3, %sd1
  %m2_0 = shl nuw i64 %m6_0, 8
  %m2_1 = shl nuw i64 %m6_1, 8
  %m2_2 = shl nuw i64 %m6_2, 8
  %m2_3 = shl nuw i64 %m6_3, 8
  %so_0 = add nuw i64 %m2_0, %sd_blk
  %so_1 = add nuw i64 %m2_1, %sd_blk
  %so_2 = add nuw i64 %m2_2, %sd_blk
  %so_3 = add nuw i64 %m2_3, %sd_blk
  %px0_0 = getelementptr inbounds i8, ptr addrspace(1) %xn_i8, i64 %o0_0
  %px1_0 = getelementptr inbounds i8, ptr addrspace(1) %xn_i8, i64 %o1_0
  %ps_0  = getelementptr inbounds float, ptr addrspace(1) %xn_sc, i64 %so_0
  %px0_1 = getelementptr inbounds i8, ptr addrspace(1) %xn_i8, i64 %o0_1
  %px1_1 = getelementptr inbounds i8, ptr addrspace(1) %xn_i8, i64 %o1_1
  %ps_1  = getelementptr inbounds float, ptr addrspace(1) %xn_sc, i64 %so_1
  %px0_2 = getelementptr inbounds i8, ptr addrspace(1) %xn_i8, i64 %o0_2
  %px1_2 = getelementptr inbounds i8, ptr addrspace(1) %xn_i8, i64 %o1_2
  %ps_2  = getelementptr inbounds float, ptr addrspace(1) %xn_sc, i64 %so_2
  %px0_3 = getelementptr inbounds i8, ptr addrspace(1) %xn_i8, i64 %o0_3
  %px1_3 = getelementptr inbounds i8, ptr addrspace(1) %xn_i8, i64 %o1_3
  %ps_3  = getelementptr inbounds float, ptr addrspace(1) %xn_sc, i64 %so_3
  ; Issue all 12 global loads in ONE parallel burst!
  %xi0_0 = load i8, ptr addrspace(1) %px0_0, align 1
  %xi1_0 = load i8, ptr addrspace(1) %px1_0, align 1
  %sc_0  = load float, ptr addrspace(1) %ps_0, align 4
  %xi0_1 = load i8, ptr addrspace(1) %px0_1, align 1
  %xi1_1 = load i8, ptr addrspace(1) %px1_1, align 1
  %sc_1  = load float, ptr addrspace(1) %ps_1, align 4
  %xi0_2 = load i8, ptr addrspace(1) %px0_2, align 1
  %xi1_2 = load i8, ptr addrspace(1) %px1_2, align 1
  %sc_2  = load float, ptr addrspace(1) %ps_2, align 4
  %xi0_3 = load i8, ptr addrspace(1) %px0_3, align 1
  %xi1_3 = load i8, ptr addrspace(1) %px1_3, align 1
  %sc_3  = load float, ptr addrspace(1) %ps_3, align 4
  ; Compute 8 sigmoids in parallel while loads return!
  %g0_0 = extractelement <8 x float> %gate0, i32 %e_0
  %g1_0 = extractelement <8 x float> %gate1, i32 %e_0
  %g0_1 = extractelement <8 x float> %gate0, i32 %e_1
  %g1_1 = extractelement <8 x float> %gate1, i32 %e_1
  %g0_2 = extractelement <8 x float> %gate0, i32 %e_2
  %g1_2 = extractelement <8 x float> %gate1, i32 %e_2
  %g0_3 = extractelement <8 x float> %gate0, i32 %e_3
  %g1_3 = extractelement <8 x float> %gate1, i32 %e_3
  %sg0_0 = call float @gemv_sigmoid_f32(float %g0_0)
  %sg1_0 = call float @gemv_sigmoid_f32(float %g1_0)
  %sg0_1 = call float @gemv_sigmoid_f32(float %g0_1)
  %sg1_1 = call float @gemv_sigmoid_f32(float %g1_1)
  %sg0_2 = call float @gemv_sigmoid_f32(float %g0_2)
  %sg1_2 = call float @gemv_sigmoid_f32(float %g1_2)
  %sg0_3 = call float @gemv_sigmoid_f32(float %g0_3)
  %sg1_3 = call float @gemv_sigmoid_f32(float %g1_3)
  ; Accumulate 4 rows!
  %xf0_0 = sitofp i8 %xi0_0 to float
  %xf1_0 = sitofp i8 %xi1_0 to float
  %xv0_0 = fmul float %xf0_0, %sc_0
  %xv1_0 = fmul float %xf1_0, %sc_0
  %m0_0  = extractelement <8 x float> %acc0, i32 %e_0
  %m1_0  = extractelement <8 x float> %acc1, i32 %e_0
  %n0_0  = call float @llvm.fma.f32(float %xv0_0, float %sg0_0, float %m0_0)
  %n1_0  = call float @llvm.fma.f32(float %xv1_0, float %sg1_0, float %m1_0)
  %a0_0  = insertelement <8 x float> %acc0, float %n0_0, i32 %e_0
  %a1_0  = insertelement <8 x float> %acc1, float %n1_0, i32 %e_0
  %xf0_1 = sitofp i8 %xi0_1 to float
  %xf1_1 = sitofp i8 %xi1_1 to float
  %xv0_1 = fmul float %xf0_1, %sc_1
  %xv1_1 = fmul float %xf1_1, %sc_1
  %m0_1  = extractelement <8 x float> %a0_0, i32 %e_1
  %m1_1  = extractelement <8 x float> %a1_0, i32 %e_1
  %n0_1  = call float @llvm.fma.f32(float %xv0_1, float %sg0_1, float %m0_1)
  %n1_1  = call float @llvm.fma.f32(float %xv1_1, float %sg1_1, float %m1_1)
  %a0_1  = insertelement <8 x float> %a0_0, float %n0_1, i32 %e_1
  %a1_1  = insertelement <8 x float> %a1_0, float %n1_1, i32 %e_1
  %xf0_2 = sitofp i8 %xi0_2 to float
  %xf1_2 = sitofp i8 %xi1_2 to float
  %xv0_2 = fmul float %xf0_2, %sc_2
  %xv1_2 = fmul float %xf1_2, %sc_2
  %m0_2  = extractelement <8 x float> %a0_1, i32 %e_2
  %m1_2  = extractelement <8 x float> %a1_1, i32 %e_2
  %n0_2  = call float @llvm.fma.f32(float %xv0_2, float %sg0_2, float %m0_2)
  %n1_2  = call float @llvm.fma.f32(float %xv1_2, float %sg1_2, float %m1_2)
  %a0_2  = insertelement <8 x float> %a0_1, float %n0_2, i32 %e_2
  %a1_2  = insertelement <8 x float> %a1_1, float %n1_2, i32 %e_2
  %xf0_3 = sitofp i8 %xi0_3 to float
  %xf1_3 = sitofp i8 %xi1_3 to float
  %xv0_3 = fmul float %xf0_3, %sc_3
  %xv1_3 = fmul float %xf1_3, %sc_3
  %m0_3  = extractelement <8 x float> %a0_2, i32 %e_3
  %m1_3  = extractelement <8 x float> %a1_2, i32 %e_3
  %n0_3  = call float @llvm.fma.f32(float %xv0_3, float %sg0_3, float %m0_3)
  %n1_3  = call float @llvm.fma.f32(float %xv1_3, float %sg1_3, float %m1_3)
  %a0_3  = insertelement <8 x float> %a0_2, float %n0_3, i32 %e_3
  %a1_3  = insertelement <8 x float> %a1_2, float %n1_3, i32 %e_3
  %e_n   = add nuw i32 %e, 4
  %ce    = icmp ult i32 %e_n, 8
  br i1 %ce, label %loop, label %done
done:
  %r0 = insertvalue { <8 x float>, <8 x float> } undef, <8 x float> %a0_3, 0
  %r1 = insertvalue { <8 x float>, <8 x float> } %r0,   <8 x float> %a1_3, 1
  ret { <8 x float>, <8 x float> } %r1
}

define amdgpu_kernel void @gemm_q8_0_hc_up_mix_wmma_w32(
    ptr addrspace(1) noalias readonly %w_q8,  ; [8192, 256] Q8_0 (row = 272 B)
    ptr addrspace(1) noalias readonly %x_f16, ; [M, 256] half (lo_f16)
    ptr addrspace(1) noalias writeonly %y_f16,; optional [M, 2048] half mirror (NULL = F32 only!)
    ptr addrspace(1) noalias readonly %xn_f16,; [M, 8192] half or i8 (xn_i8)
    ptr addrspace(1) noalias readonly %xn_sc, ; [M, 256] float (non-NULL = Q8 xn!)
    ptr addrspace(1) noalias writeonly %y_cur,; [M, 2048] float
    i32 %M) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x() ; 0..127
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5                      ; 0..3
  %lane  = and i32 %tid, 31
  %col   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4

  ; 8-row blocked L2/MALL tile swizzle on d_wg (0..31)
  %M_t64   = add nuw i32 %M, 63
  %m_tiles = lshr i32 %M_t64, 6
  %grp_id  = lshr i32 %gid, 8
  %grp_rm  = and i32 %gid, 255
  %m_base  = shl nuw i32 %grp_id, 3
  %m_left  = sub nuw i32 %m_tiles, %m_base
  %lt8     = icmp ult i32 %m_left, 8
  %m_in_g  = select i1 %lt8, i32 %m_left, i32 8
  %d_wg    = udiv i32 %grp_rm, %m_in_g
  %m_off   = urem i32 %grp_rm, %m_in_g
  %m_tile  = add nuw i32 %m_base, %m_off
  %m_wg    = shl nuw i32 %m_tile, 6
  %d_wg64  = shl nuw i32 %d_wg, 6
  %Mm1     = sub nuw i32 %M, 1

  ; Cooperative X loader (128T -> 32 rows x 4 chunks of 8 halves x 2 passes = 64M x 32K!)
  %xr0_l   = lshr i32 %tid, 2
  %xr1_l   = add nuw i32 %xr0_l, 32
  %xc_l    = and i32 %tid, 3
  %xsw     = and i32 %xr0_l, 6
  %xsw_s   = lshr i32 %xsw, 1
  %xsc_l   = xor i32 %xc_l, %xsw_s
  %xc8     = shl nuw i32 %xc_l, 3
  %xc8_64  = zext i32 %xc8 to i64
  %xr0_g   = add nuw i32 %m_wg, %xr0_l
  %xr0_ok  = icmp ult i32 %xr0_g, %M
  %xr0_c   = select i1 %xr0_ok, i32 %xr0_g, i32 %Mm1
  %xr0_64  = zext i32 %xr0_c to i64
  %xo0_b   = shl nuw i64 %xr0_64, 8
  %xo0     = add nuw i64 %xo0_b, %xc8_64
  %px_0    = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo0
  %xr1_g   = add nuw i32 %m_wg, %xr1_l
  %xr1_ok  = icmp ult i32 %xr1_g, %M
  %xr1_c   = select i1 %xr1_ok, i32 %xr1_g, i32 %Mm1
  %xr1_64  = zext i32 %xr1_c to i64
  %xo1_b   = shl nuw i64 %xr1_64, 8
  %xo1     = add nuw i64 %xo1_b, %xc8_64
  %px_1    = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo1

  ; Cooperative W loader (128T -> 64 rows x 2 halves of 16 weights = 64D x 32K!)
  %w_row   = lshr i32 %tid, 1 ; 0..63
  %w_hlf   = and i32 %tid, 1  ; 0 or 1
  %w_drow  = add nuw i32 %d_wg64, %w_row
  %w_d64   = zext i32 %w_drow to i64
  %w_sw    = lshr i32 %w_row, 1
  %w_swm   = and i32 %w_sw, 3
  %w_c0b   = shl nuw i32 %w_hlf, 1 ; 0 or 2
  %w_c1b   = or i32 %w_c0b, 1      ; 1 or 3
  %w_sc0   = xor i32 %w_c0b, %w_swm
  %w_sc1   = xor i32 %w_c1b, %w_swm
  %w_hlf_b = icmp ne i32 %w_hlf, 0
  %w_qoff  = select i1 %w_hlf_b, i64 18, i64 2

  ; Wave subtile coordinates (2M x 2D -> 32M x 32D = 4 subtiles!)
  %mw      = lshr i32 %wave, 1
  %dw      = and i32 %wave, 1
  %ml_base = shl nuw i32 %mw, 5
  %dl_base = shl nuw i32 %dw, 5
  %ml_a    = add nuw i32 %ml_base, %col
  %ml_b    = add nuw i32 %ml_a, 16
  %dl_a    = add nuw i32 %dl_base, %col
  %dl_b    = add nuw i32 %dl_a, 16
  %c_sw    = lshr i32 %col, 1
  %c_swm   = and i32 %c_sw, 3
  %kc0     = xor i32 0, %c_swm
  %kc1     = xor i32 1, %c_swm
  %kc2     = xor i32 2, %c_swm
  %kc3     = xor i32 3, %c_swm

  %m_b0    = add nuw i32 %m_wg, %ml_base
  %m_b1    = add nuw i32 %m_b0, 16
  %d_g0    = add nuw i32 %d_wg64, %dl_a
  %d_g1    = add nuw i32 %d_wg64, %dl_b
  %dg0_64  = zext i32 %d_g0 to i64
  %dg1_64  = zext i32 %d_g1 to i64
  br label %s_loop

s_loop:
  %s     = phi i32 [ 0, %entry ], [ %s_n, %s_next ]
  %mix00 = phi <8 x float> [ zeroinitializer, %entry ], [ %mix00_n, %s_next ]
  %mix01 = phi <8 x float> [ zeroinitializer, %entry ], [ %mix01_n, %s_next ]
  %mix10 = phi <8 x float> [ zeroinitializer, %entry ], [ %mix10_n, %s_next ]
  %mix11 = phi <8 x float> [ zeroinitializer, %entry ], [ %mix11_n, %s_next ]
  %cs    = icmp ult i32 %s, 4
  br i1 %cs, label %s_body, label %store_cur

s_body:
  %s64   = zext i32 %s to i64
  %s2k   = shl nuw i64 %s64, 11
  %wr_s  = add nuw i64 %s2k, %w_d64
  %wb_s  = mul nuw i64 %wr_s, 272
  %wp_s  = getelementptr inbounds i8, ptr addrspace(1) %w_q8, i64 %wb_s

  ; Prologue: load k=0 into LDS buf 0
  %pxv0  = load <8 x half>, ptr addrspace(1) %px_0, align 16
  %pxv1  = load <8 x half>, ptr addrspace(1) %px_1, align 16
  %pdh   = load half, ptr addrspace(1) %wp_s, align 2
  %ppq   = getelementptr inbounds i8, ptr addrspace(1) %wp_s, i64 %w_qoff
  %pwq   = load <4 x i32>, ptr addrspace(1) %ppq, align 2
  %psc2a = insertelement <2 x half> undef, half %pdh, i32 0
  %psc2  = shufflevector <2 x half> %psc2a, <2 x half> undef, <2 x i32> zeroinitializer
  %pw0   = extractelement <4 x i32> %pwq, i32 0
  %pw1   = extractelement <4 x i32> %pwq, i32 1
  %pw2   = extractelement <4 x i32> %pwq, i32 2
  %pw3   = extractelement <4 x i32> %pwq, i32 3
  %pwh0  = call fastcc <8 x half> @q8xf16_deq8(i32 %pw0, i32 %pw1, <2 x half> %psc2)
  %pwh1  = call fastcc <8 x half> @q8xf16_deq8(i32 %pw2, i32 %pw3, <2 x half> %psc2)

  %lx0_p = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_x, i32 0, i32 0, i32 %xr0_l, i32 %xsc_l
  %lx1_p = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_x, i32 0, i32 0, i32 %xr1_l, i32 %xsc_l
  %lw0_p = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_w, i32 0, i32 0, i32 %w_row, i32 %w_sc0
  %lw1_p = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_w, i32 0, i32 0, i32 %w_row, i32 %w_sc1
  store <8 x half> %pxv0, ptr addrspace(3) %lx0_p, align 16
  store <8 x half> %pxv1, ptr addrspace(3) %lx1_p, align 16
  store <8 x half> %pwh0, ptr addrspace(3) %lw0_p, align 16
  store <8 x half> %pwh1, ptr addrspace(3) %lw1_p, align 16
  call void @wg_barrier_gemv()
  br label %k_loop

k_loop:
  %k   = phi i32 [ 0, %s_body ], [ %k_n, %k_done ]
  %g00 = phi <8 x float> [ zeroinitializer, %s_body ], [ %g00_1, %k_done ]
  %g01 = phi <8 x float> [ zeroinitializer, %s_body ], [ %g01_1, %k_done ]
  %g10 = phi <8 x float> [ zeroinitializer, %s_body ], [ %g10_1, %k_done ]
  %g11 = phi <8 x float> [ zeroinitializer, %s_body ], [ %g11_1, %k_done ]
  %ck  = icmp ult i32 %k, 8
  br i1 %ck, label %k_comp, label %s_next

k_comp:
  %buf    = and i32 %k, 1
  %nxt    = xor i32 %buf, 1
  %k_n    = add nuw i32 %k, 1
  %has_nx = icmp ult i32 %k_n, 8
  br i1 %has_nx, label %pf_nx, label %do_wmma

pf_nx:
  %kn64  = zext i32 %k_n to i64
  %kx32  = shl nuw i64 %kn64, 5
  %px0_n = getelementptr inbounds half, ptr addrspace(1) %px_0, i64 %kx32
  %px1_n = getelementptr inbounds half, ptr addrspace(1) %px_1, i64 %kx32
  %pf_x0 = load <8 x half>, ptr addrspace(1) %px0_n, align 16
  %pf_x1 = load <8 x half>, ptr addrspace(1) %px1_n, align 16
  %kw34  = mul nuw i64 %kn64, 34
  %pwk   = getelementptr inbounds i8, ptr addrspace(1) %wp_s, i64 %kw34
  %pf_dh = load half, ptr addrspace(1) %pwk, align 2
  %pqk   = getelementptr inbounds i8, ptr addrspace(1) %pwk, i64 %w_qoff
  %pf_wq = load <4 x i32>, ptr addrspace(1) %pqk, align 2
  br label %do_wmma

do_wmma:
  %x0_p = phi <8 x half> [ undef, %k_comp ], [ %pf_x0, %pf_nx ]
  %x1_p = phi <8 x half> [ undef, %k_comp ], [ %pf_x1, %pf_nx ]
  %dh_p = phi half       [ undef, %k_comp ], [ %pf_dh, %pf_nx ]
  %wq_p = phi <4 x i32>  [ undef, %k_comp ], [ %pf_wq, %pf_nx ]

  %z0    = and i32 %k, 16
  %mla_b = or i32 %ml_a, %z0
  %mlb_b = or i32 %ml_b, %z0
  %dla_b = or i32 %dl_a, %z0
  %dlb_b = or i32 %dl_b, %z0
  %kc0_b = or i32 %kc0,  %z0
  %kc1_b = or i32 %kc1,  %z0
  %kc2_b = or i32 %kc2,  %z0
  %kc3_b = or i32 %kc3,  %z0

  ; K-half 0 (cols 0..15): 4 pure FP16 WMMAs!
  %xa0   = call fastcc <16 x half> @hcu_ld_x16(i32 %buf, i32 %mla_b, i32 %kc0_b, i32 %kc1_b)
  %xb0   = call fastcc <16 x half> @hcu_ld_x16(i32 %buf, i32 %mlb_b, i32 %kc0_b, i32 %kc1_b)
  %wa0   = call fastcc <16 x half> @hcu_ld_w16(i32 %buf, i32 %dla_b, i32 %kc0_b, i32 %kc1_b)
  %g00_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0, <16 x half> %wa0, <8 x float> %g00)
  %g10_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xb0, <16 x half> %wa0, <8 x float> %g10)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %wb0   = call fastcc <16 x half> @hcu_ld_w16(i32 %buf, i32 %dlb_b, i32 %kc0_b, i32 %kc1_b)
  %g01_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0, <16 x half> %wb0, <8 x float> %g01)
  %g11_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xb0, <16 x half> %wb0, <8 x float> %g11)
  call void @llvm.amdgcn.sched.barrier(i32 0)

  ; K-half 1 (cols 16..31): 4 pure FP16 WMMAs!
  %xa1   = call fastcc <16 x half> @hcu_ld_x16(i32 %buf, i32 %mla_b, i32 %kc2_b, i32 %kc3_b)
  %xb1   = call fastcc <16 x half> @hcu_ld_x16(i32 %buf, i32 %mlb_b, i32 %kc2_b, i32 %kc3_b)
  %wa1   = call fastcc <16 x half> @hcu_ld_w16(i32 %buf, i32 %dla_b, i32 %kc2_b, i32 %kc3_b)
  %g00_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1, <16 x half> %wa1, <8 x float> %g00_0)
  %g10_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xb1, <16 x half> %wa1, <8 x float> %g10_0)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %wb1   = call fastcc <16 x half> @hcu_ld_w16(i32 %buf, i32 %dlb_b, i32 %kc2_b, i32 %kc3_b)
  %g01_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1, <16 x half> %wb1, <8 x float> %g01_0)
  %g11_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xb1, <16 x half> %wb1, <8 x float> %g11_0)

  br i1 %has_nx, label %st_next, label %k_done

st_next:
  %nsc2a = insertelement <2 x half> undef, half %dh_p, i32 0
  %nsc2  = shufflevector <2 x half> %nsc2a, <2 x half> undef, <2 x i32> zeroinitializer
  %nw0   = extractelement <4 x i32> %wq_p, i32 0
  %nw1   = extractelement <4 x i32> %wq_p, i32 1
  %nw2   = extractelement <4 x i32> %wq_p, i32 2
  %nw3   = extractelement <4 x i32> %wq_p, i32 3
  %nwh0  = call fastcc <8 x half> @q8xf16_deq8(i32 %nw0, i32 %nw1, <2 x half> %nsc2)
  %nwh1  = call fastcc <8 x half> @q8xf16_deq8(i32 %nw2, i32 %nw3, <2 x half> %nsc2)
  %lx0_n = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_x, i32 0, i32 %nxt, i32 %xr0_l, i32 %xsc_l
  %lx1_n = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_x, i32 0, i32 %nxt, i32 %xr1_l, i32 %xsc_l
  %lw0_n = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_w, i32 0, i32 %nxt, i32 %w_row, i32 %w_sc0
  %lw1_n = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_w, i32 0, i32 %nxt, i32 %w_row, i32 %w_sc1
  store <8 x half> %x0_p, ptr addrspace(3) %lx0_n, align 16
  store <8 x half> %x1_p, ptr addrspace(3) %lx1_n, align 16
  store <8 x half> %nwh0, ptr addrspace(3) %lw0_n, align 16
  store <8 x half> %nwh1, ptr addrspace(3) %lw1_n, align 16
  call void @wg_barrier_gemv()
  br label %k_done

k_done:
  br label %k_loop

s_next:
  %sd0     = add nuw i64 %s2k, %dg0_64
  %mp0     = call { <8 x float>, <8 x float> } @hcu_mix_accum_pair(<8 x float> %mix00, <8 x float> %mix01, <8 x float> %g00, <8 x float> %g01, ptr addrspace(1) %xn_f16, ptr addrspace(1) %xn_sc, i32 %m_b0, i32 %half, i32 %Mm1, i64 %sd0)
  %mix00_n = extractvalue { <8 x float>, <8 x float> } %mp0, 0
  %mix01_n = extractvalue { <8 x float>, <8 x float> } %mp0, 1
  %mp1     = call { <8 x float>, <8 x float> } @hcu_mix_accum_pair(<8 x float> %mix10, <8 x float> %mix11, <8 x float> %g10, <8 x float> %g11, ptr addrspace(1) %xn_f16, ptr addrspace(1) %xn_sc, i32 %m_b1, i32 %half, i32 %Mm1, i64 %sd0)
  %mix10_n = extractvalue { <8 x float>, <8 x float> } %mp1, 0
  %mix11_n = extractvalue { <8 x float>, <8 x float> } %mp1, 1
  %s_n     = add nuw i32 %s, 1
  call void @wg_barrier_gemv()
  br label %s_loop

store_cur:
  %q25 = insertelement <8 x float> undef, float 0.25, i32 0
  %q25v = shufflevector <8 x float> %q25, <8 x float> undef, <8 x i32> zeroinitializer
  %o00 = fmul <8 x float> %mix00, %q25v
  %o01 = fmul <8 x float> %mix01, %q25v
  %o10 = fmul <8 x float> %mix10, %q25v
  %o11 = fmul <8 x float> %mix11, %q25v
  call void @wmma_store_subtile_dual(<8 x float> %o00, ptr addrspace(1) %y_cur, ptr addrspace(1) %y_f16, i32 %m_b0, i32 %half, i32 %M, i64 %dg0_64, i64 2048)
  call void @wmma_store_subtile_dual(<8 x float> %o01, ptr addrspace(1) %y_cur, ptr addrspace(1) %y_f16, i32 %m_b0, i32 %half, i32 %M, i64 %dg1_64, i64 2048)
  call void @wmma_store_subtile_dual(<8 x float> %o10, ptr addrspace(1) %y_cur, ptr addrspace(1) %y_f16, i32 %m_b1, i32 %half, i32 %M, i64 %dg0_64, i64 2048)
  call void @wmma_store_subtile_dual(<8 x float> %o11, ptr addrspace(1) %y_cur, ptr addrspace(1) %y_f16, i32 %m_b1, i32 %half, i32 %M, i64 %dg1_64, i64 2048)
  ret void
}

; ---------- 17. Single-Dispatch BF16 WMMA GEMM (PLE Key [8192,2048] + Value [2048,2048], cuts 5.12 GB -> 40 MB!) ----------
; Grid: ceil(N/64) * ceil(M/32) * 128, WG = 128 (4 Wave32s, 32M x 16N per wave)

define internal fastcc <8 x i16> @x8_load_16(ptr addrspace(1) %x_base, i64 %elem_off, i1 %w_f16, i1 %x_f16) alwaysinline {
entry:
  br i1 %x_f16, label %ld_h, label %ld_f
ld_h:
  %ph  = getelementptr inbounds half, ptr addrspace(1) %x_base, i64 %elem_off
  %vh  = load <8 x half>, ptr addrspace(1) %ph, align 16
  br i1 %w_f16, label %ret_hh, label %h_to_bf
ret_hh:
  %hi  = bitcast <8 x half> %vh to <8 x i16>
  ret <8 x i16> %hi
h_to_bf:
  %hf0 = shufflevector <8 x half> %vh, <8 x half> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %hf1 = shufflevector <8 x half> %vh, <8 x half> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %fv0 = fpext <4 x half> %hf0 to <4 x float>
  %fv1 = fpext <4 x half> %hf1 to <4 x float>
  br label %to_bf
ld_f:
  %pf0 = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %elem_off
  %pf1 = getelementptr inbounds float, ptr addrspace(1) %pf0, i64 4
  %v0  = load <4 x float>, ptr addrspace(1) %pf0, align 16
  %v1  = load <4 x float>, ptr addrspace(1) %pf1, align 16
  br i1 %w_f16, label %f_to_h, label %to_bf
f_to_h:
  %th0 = fptrunc <4 x float> %v0 to <4 x half>
  %th1 = fptrunc <4 x float> %v1 to <4 x half>
  %th8 = shufflevector <4 x half> %th0, <4 x half> %th1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %ti8 = bitcast <8 x half> %th8 to <8 x i16>
  ret <8 x i16> %ti8
to_bf:
  %b_v0 = phi <4 x float> [ %fv0, %h_to_bf ], [ %v0, %ld_f ]
  %b_v1 = phi <4 x float> [ %fv1, %h_to_bf ], [ %v1, %ld_f ]
  %u0 = bitcast <4 x float> %b_v0 to <4 x i32>
  %u1 = bitcast <4 x float> %b_v1 to <4 x i32>
  %b0 = lshr <4 x i32> %u0, <i32 16, i32 16, i32 16, i32 16>
  %b1 = lshr <4 x i32> %u1, <i32 16, i32 16, i32 16, i32 16>
  %l0 = and <4 x i32> %b0, <i32 1, i32 1, i32 1, i32 1>
  %l1 = and <4 x i32> %b1, <i32 1, i32 1, i32 1, i32 1>
  %r0 = add <4 x i32> %u0, <i32 32767, i32 32767, i32 32767, i32 32767>
  %r1 = add <4 x i32> %u1, <i32 32767, i32 32767, i32 32767, i32 32767>
  %a0 = add <4 x i32> %r0, %l0
  %a1 = add <4 x i32> %r1, %l1
  %s0 = lshr <4 x i32> %a0, <i32 16, i32 16, i32 16, i32 16>
  %s1 = lshr <4 x i32> %a1, <i32 16, i32 16, i32 16, i32 16>
  %h0 = trunc <4 x i32> %s0 to <4 x i16>
  %h1 = trunc <4 x i32> %s1 to <4 x i16>
  %h8 = shufflevector <4 x i16> %h0, <4 x i16> %h1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  ret <8 x i16> %h8
}

; v2.9.0 Wave Q7B: Unified 64M x 64N x K=32 4-Wave DB XOR-Swizzled BF16/FP16 WMMA!
; N_flags: bit 31 = w_f16 (FP16 weights & WMMA), bit 30 = x_f16 (FP16 activations)
define amdgpu_kernel void @gemm_bf16_wmma_w32(
    ptr addrspace(1) noalias readonly %w_bf16,
    ptr addrspace(1) noalias readonly %x_f32,
    ptr addrspace(1) noalias writeonly %y_f32,
    i32 %N_flags,
    i32 %K,
    i32 %M) #0 {
entry:
  %w_f16 = icmp slt i32 %N_flags, 0
  %xf_b  = and i32 %N_flags, 1073741824
  %x_f16 = icmp ne i32 %xf_b, 0
  %N     = and i32 %N_flags, 1073741823
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %col   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4

  %N63     = add nuw i32 %N, 63
  %n_wgx   = lshr i32 %N63, 6
  %M63     = add nuw i32 %M, 63
  %m_tiles = lshr i32 %M63, 6
  %grp_sz  = shl nuw i32 %n_wgx, 3
  %grp_id  = udiv i32 %gid, %grp_sz
  %grp_rm  = urem i32 %gid, %grp_sz
  %m_base  = shl nuw i32 %grp_id, 3
  %m_left  = sub nuw i32 %m_tiles, %m_base
  %lt8     = icmp ult i32 %m_left, 8
  %m_in_g  = select i1 %lt8, i32 %m_left, i32 8
  %n_wg    = udiv i32 %grp_rm, %m_in_g
  %m_off   = urem i32 %grp_rm, %m_in_g
  %m_t     = add nuw i32 %m_base, %m_off
  %m_wg    = shl nuw i32 %m_t, 6
  %n_wg64 = shl nuw i32 %n_wg, 6
  %Nm1   = sub nuw i32 %N, 1
  %Mm1   = sub nuw i32 %M, 1
  %K64   = zext i32 %K to i64
  %N64   = zext i32 %N to i64
  %nblk  = lshr i32 %K, 5

  ; Cooperative X & W loaders (128T -> 32 rows x 4 chunks of 8 elems x 2 passes = 64 x 32!)
  %r0_l  = lshr i32 %tid, 2
  %r1_l  = add nuw i32 %r0_l, 32
  %c_l   = and i32 %tid, 3
  %sw_l  = lshr i32 %r0_l, 1
  %sw_m  = and i32 %sw_l, 3
  %sc_l  = xor i32 %c_l, %sw_m
  %c8    = shl nuw i32 %c_l, 3
  %c8_64 = zext i32 %c8 to i64

  %xr0_g = add nuw i32 %m_wg, %r0_l
  %xr0_o = icmp ult i32 %xr0_g, %M
  %xr0_c = select i1 %xr0_o, i32 %xr0_g, i32 %Mm1
  %xr0_6 = zext i32 %xr0_c to i64
  %xo0_a = mul nuw i64 %xr0_6, %K64
  %xo0   = add nuw i64 %xo0_a, %c8_64
  %px_0  = getelementptr inbounds float, ptr addrspace(1) %x_f32, i64 %xo0

  %xr1_g = add nuw i32 %m_wg, %r1_l
  %xr1_o = icmp ult i32 %xr1_g, %M
  %xr1_c = select i1 %xr1_o, i32 %xr1_g, i32 %Mm1
  %xr1_6 = zext i32 %xr1_c to i64
  %xo1_a = mul nuw i64 %xr1_6, %K64
  %xo1   = add nuw i64 %xo1_a, %c8_64
  %px_1  = getelementptr inbounds float, ptr addrspace(1) %x_f32, i64 %xo1

  %wr0_g = add nuw i32 %n_wg64, %r0_l
  %wr0_o = icmp ult i32 %wr0_g, %N
  %wr0_c = select i1 %wr0_o, i32 %wr0_g, i32 %Nm1
  %wr0_6 = zext i32 %wr0_c to i64
  %wo0_a = mul nuw i64 %wr0_6, %K64
  %wo0   = add nuw i64 %wo0_a, %c8_64
  %pw_0  = getelementptr inbounds i16, ptr addrspace(1) %w_bf16, i64 %wo0

  %wr1_g = add nuw i32 %n_wg64, %r1_l
  %wr1_o = icmp ult i32 %wr1_g, %N
  %wr1_c = select i1 %wr1_o, i32 %wr1_g, i32 %Nm1
  %wr1_6 = zext i32 %wr1_c to i64
  %wo1_a = mul nuw i64 %wr1_6, %K64
  %wo1   = add nuw i64 %wo1_a, %c8_64
  %pw_1  = getelementptr inbounds i16, ptr addrspace(1) %w_bf16, i64 %wo1

  ; Wave subtile coordinates (2M x 2N -> 32M x 32N)
  %mw      = lshr i32 %wave, 1
  %nw      = and i32 %wave, 1
  %ml_base = shl nuw i32 %mw, 5
  %nl_base = shl nuw i32 %nw, 5
  %ml_a    = add nuw i32 %ml_base, %col
  %ml_b    = add nuw i32 %ml_a, 16
  %nl_a    = add nuw i32 %nl_base, %col
  %nl_b    = add nuw i32 %nl_a, 16
  %c_sw    = lshr i32 %col, 1
  %c_swm   = and i32 %c_sw, 3
  %kc0     = xor i32 0, %c_swm
  %kc1     = xor i32 1, %c_swm
  %kc2     = xor i32 2, %c_swm
  %kc3     = xor i32 3, %c_swm

  ; Prologue: load k=0 into buf 0
  %pxv0 = call fastcc <8 x i16> @x8_load_16(ptr addrspace(1) %x_f32, i64 %xo0, i1 %w_f16, i1 %x_f16)
  %pxv1 = call fastcc <8 x i16> @x8_load_16(ptr addrspace(1) %x_f32, i64 %xo1, i1 %w_f16, i1 %x_f16)
  %pwv0 = load <8 x i16>, ptr addrspace(1) %pw_0, align 16
  %pwv1 = load <8 x i16>, ptr addrspace(1) %pw_1, align 16
  %lx0_p = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_x, i32 0, i32 0, i32 %r0_l, i32 %sc_l
  %lx1_p = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_x, i32 0, i32 0, i32 %r1_l, i32 %sc_l
  %lw0_p = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_w, i32 0, i32 0, i32 %r0_l, i32 %sc_l
  %lw1_p = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_w, i32 0, i32 0, i32 %r1_l, i32 %sc_l
  store <8 x i16> %pxv0, ptr addrspace(3) %lx0_p, align 16
  store <8 x i16> %pxv1, ptr addrspace(3) %lx1_p, align 16
  store <8 x i16> %pwv0, ptr addrspace(3) %lw0_p, align 16
  store <8 x i16> %pwv1, ptr addrspace(3) %lw1_p, align 16
  call void @wg_barrier_gemv()
  br label %k_loop

k_loop:
  %k   = phi i32 [ 0, %entry ], [ %k_n, %k_done ]
  %c00 = phi <8 x float> [ zeroinitializer, %entry ], [ %c00_1, %k_done ]
  %c01 = phi <8 x float> [ zeroinitializer, %entry ], [ %c01_1, %k_done ]
  %c10 = phi <8 x float> [ zeroinitializer, %entry ], [ %c10_1, %k_done ]
  %c11 = phi <8 x float> [ zeroinitializer, %entry ], [ %c11_1, %k_done ]
  %ck  = icmp ult i32 %k, %nblk
  br i1 %ck, label %k_comp, label %store_out

k_comp:
  %buf    = and i32 %k, 1
  %nxt    = xor i32 %buf, 1
  %k_n    = add nuw i32 %k, 1
  %has_nx = icmp ult i32 %k_n, %nblk
  br i1 %has_nx, label %pf_nx, label %do_wmma

pf_nx:
  %kn64  = zext i32 %k_n to i64
  %ko32  = shl nuw i64 %kn64, 5
  %xo0_n = add nuw i64 %xo0, %ko32
  %xo1_n = add nuw i64 %xo1, %ko32
  %pw0_n = getelementptr inbounds i16, ptr addrspace(1) %pw_0, i64 %ko32
  %pw1_n = getelementptr inbounds i16, ptr addrspace(1) %pw_1, i64 %ko32
  %pf_x0 = call fastcc <8 x i16> @x8_load_16(ptr addrspace(1) %x_f32, i64 %xo0_n, i1 %w_f16, i1 %x_f16)
  %pf_x1 = call fastcc <8 x i16> @x8_load_16(ptr addrspace(1) %x_f32, i64 %xo1_n, i1 %w_f16, i1 %x_f16)
  %pf_w0 = load <8 x i16>, ptr addrspace(1) %pw0_n, align 16
  %pf_w1 = load <8 x i16>, ptr addrspace(1) %pw1_n, align 16
  br label %do_wmma

do_wmma:
  %x0_p = phi <8 x i16> [ undef, %k_comp ], [ %pf_x0, %pf_nx ]
  %x1_p = phi <8 x i16> [ undef, %k_comp ], [ %pf_x1, %pf_nx ]
  %w0_p = phi <8 x i16> [ undef, %k_comp ], [ %pf_w0, %pf_nx ]
  %w1_p = phi <8 x i16> [ undef, %k_comp ], [ %pf_w1, %pf_nx ]

  %xa0_h = call fastcc <16 x half> @hcu_ld_x16(i32 %buf, i32 %ml_a, i32 %kc0, i32 %kc1)
  %xb0_h = call fastcc <16 x half> @hcu_ld_x16(i32 %buf, i32 %ml_b, i32 %kc0, i32 %kc1)
  %wa0_h = call fastcc <16 x half> @hcu_ld_w16(i32 %buf, i32 %nl_a, i32 %kc0, i32 %kc1)
  %wb0_h = call fastcc <16 x half> @hcu_ld_w16(i32 %buf, i32 %nl_b, i32 %kc0, i32 %kc1)
  %xa1_h = call fastcc <16 x half> @hcu_ld_x16(i32 %buf, i32 %ml_a, i32 %kc2, i32 %kc3)
  %xb1_h = call fastcc <16 x half> @hcu_ld_x16(i32 %buf, i32 %ml_b, i32 %kc2, i32 %kc3)
  %wa1_h = call fastcc <16 x half> @hcu_ld_w16(i32 %buf, i32 %nl_a, i32 %kc2, i32 %kc3)
  %wb1_h = call fastcc <16 x half> @hcu_ld_w16(i32 %buf, i32 %nl_b, i32 %kc2, i32 %kc3)
  br i1 %w_f16, label %wmma_f16, label %wmma_bf16

wmma_f16:
  %f00_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_h, <16 x half> %wa0_h, <8 x float> %c00)
  %f01_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_h, <16 x half> %wb0_h, <8 x float> %c01)
  %f10_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xb0_h, <16 x half> %wa0_h, <8 x float> %c10)
  %f11_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xb0_h, <16 x half> %wb0_h, <8 x float> %c11)
  %f00_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_h, <16 x half> %wa1_h, <8 x float> %f00_0)
  %f01_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_h, <16 x half> %wb1_h, <8 x float> %f01_0)
  %f10_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xb1_h, <16 x half> %wa1_h, <8 x float> %f10_0)
  %f11_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xb1_h, <16 x half> %wb1_h, <8 x float> %f11_0)
  br label %wmma_join

wmma_bf16:
  %xa0   = bitcast <16 x half> %xa0_h to <16 x i16>
  %xb0   = bitcast <16 x half> %xb0_h to <16 x i16>
  %wa0   = bitcast <16 x half> %wa0_h to <16 x i16>
  %wb0   = bitcast <16 x half> %wb0_h to <16 x i16>
  %b00_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %xa0, <16 x i16> %wa0, <8 x float> %c00)
  %b01_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %xa0, <16 x i16> %wb0, <8 x float> %c01)
  %b10_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %xb0, <16 x i16> %wa0, <8 x float> %c10)
  %b11_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %xb0, <16 x i16> %wb0, <8 x float> %c11)
  %xa1   = bitcast <16 x half> %xa1_h to <16 x i16>
  %xb1   = bitcast <16 x half> %xb1_h to <16 x i16>
  %wa1   = bitcast <16 x half> %wa1_h to <16 x i16>
  %wb1   = bitcast <16 x half> %wb1_h to <16 x i16>
  %b00_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %xa1, <16 x i16> %wa1, <8 x float> %b00_0)
  %b01_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %xa1, <16 x i16> %wb1, <8 x float> %b01_0)
  %b10_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %xb1, <16 x i16> %wa1, <8 x float> %b10_0)
  %b11_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16> %xb1, <16 x i16> %wb1, <8 x float> %b11_0)
  br label %wmma_join

wmma_join:
  %c00_1 = phi <8 x float> [ %f00_1, %wmma_f16 ], [ %b00_1, %wmma_bf16 ]
  %c01_1 = phi <8 x float> [ %f01_1, %wmma_f16 ], [ %b01_1, %wmma_bf16 ]
  %c10_1 = phi <8 x float> [ %f10_1, %wmma_f16 ], [ %b10_1, %wmma_bf16 ]
  %c11_1 = phi <8 x float> [ %f11_1, %wmma_f16 ], [ %b11_1, %wmma_bf16 ]

  br i1 %has_nx, label %st_nx, label %k_done

st_nx:
  %lx0_n = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_x, i32 0, i32 %nxt, i32 %r0_l, i32 %sc_l
  %lx1_n = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_x, i32 0, i32 %nxt, i32 %r1_l, i32 %sc_l
  %lw0_n = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_w, i32 0, i32 %nxt, i32 %r0_l, i32 %sc_l
  %lw1_n = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_hcu_w, i32 0, i32 %nxt, i32 %r1_l, i32 %sc_l
  store <8 x i16> %x0_p, ptr addrspace(3) %lx0_n, align 16
  store <8 x i16> %x1_p, ptr addrspace(3) %lx1_n, align 16
  store <8 x i16> %w0_p, ptr addrspace(3) %lw0_n, align 16
  store <8 x i16> %w1_p, ptr addrspace(3) %lw1_n, align 16
  call void @wg_barrier_gemv()
  br label %k_done

k_done:
  br label %k_loop

store_out:
  %m_b0  = add nuw i32 %m_wg, %ml_base
  %m_b1  = add nuw i32 %m_b0, 16
  %n_g0  = add nuw i32 %n_wg64, %nl_a
  %n_g1  = add nuw i32 %n_wg64, %nl_b
  %ok_n0 = icmp ult i32 %n_g0, %N
  br i1 %ok_n0, label %st0, label %chk1
st0:
  %ng0_64 = zext i32 %n_g0 to i64
  call void @wmma_store_subtile(<8 x float> %c00, ptr addrspace(1) %y_f32, i32 %m_b0, i32 %half, i32 %M, i64 %ng0_64, i64 %N64)
  call void @wmma_store_subtile(<8 x float> %c10, ptr addrspace(1) %y_f32, i32 %m_b1, i32 %half, i32 %M, i64 %ng0_64, i64 %N64)
  br label %chk1
chk1:
  %ok_n1 = icmp ult i32 %n_g1, %N
  br i1 %ok_n1, label %st1, label %exit
st1:
  %ng1_64 = zext i32 %n_g1 to i64
  call void @wmma_store_subtile(<8 x float> %c01, ptr addrspace(1) %y_f32, i32 %m_b0, i32 %half, i32 %M, i64 %ng1_64, i64 %N64)
  call void @wmma_store_subtile(<8 x float> %c11, ptr addrspace(1) %y_f32, i32 %m_b1, i32 %half, i32 %M, i64 %ng1_64, i64 %N64)
  br label %exit

exit:
  ret void
}

; ============================================================================
; Stage 9B: Native RDNA 3.5 v_dot4_i32_iu8 (sudot4) B=2..8 Verify Kernels
; ============================================================================
; 3-op borrow-free Q6_K SWAR unpack: 4x unsigned 6-bit [0..63] -> 4x signed int8 [-32..31]
; Formally proved in Z3 SMT Theorem 7 across all 2^24 valid 4x6-bit words!
define internal i32 @q6k_u6_to_s8x4(i32 %u) alwaysinline {
  %v = xor i32 %u, 538976288     ; 0x20202020
  %s = and i32 %v, 538976288     ; bit 5 == 1 iff u < 32
  %m = mul i32 %s, 6             ; 0xC0 in negative bytes, 0x00 in non-negative (zero byte carry!)
  %w = or  i32 %v, %m            ; 0xE0..0xFF (-32..-1) or 0x00..0x1F (0..31)
  ret i32 %w
}

define internal float @q6k_sdot4_pair_one(
    i32 %w_lo, i32 %w_hi, float %sc_lo, float %sc_hi,
    ptr addrspace(1) %xi_base, ptr addrspace(1) %xs_base,
    i64 %kl64, i64 %kh64, i64 %qbl64, i64 %qbh64, float %acc) alwaysinline {
  %pxl = getelementptr inbounds i8, ptr addrspace(1) %xi_base, i64 %kl64
  %pxh = getelementptr inbounds i8, ptr addrspace(1) %xi_base, i64 %kh64
  %xl  = load i32, ptr addrspace(1) %pxl, align 4
  %xh  = load i32, ptr addrspace(1) %pxh, align 4
  %psl = getelementptr inbounds float, ptr addrspace(1) %xs_base, i64 %qbl64
  %psh = getelementptr inbounds float, ptr addrspace(1) %xs_base, i64 %qbh64
  %sl  = load float, ptr addrspace(1) %psl, align 4
  %sh  = load float, ptr addrspace(1) %psh, align 4
  %dl  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w_lo, i1 true, i32 %xl, i32 0, i1 false)
  %dh  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w_hi, i1 true, i32 %xh, i32 0, i1 false)
  %dlf = sitofp i32 %dl to float
  %dhf = sitofp i32 %dh to float
  %ml  = fmul float %sc_lo, %sl
  %mh  = fmul float %sc_hi, %sh
  %a1  = call float @llvm.fma.f32(float %ml, float %dlf, float %acc)
  %a2  = call float @llvm.fma.f32(float %mh, float %dhf, float %a1)
  ret float %a2
}

; Stage 9B-1 + Fix 6b: Coalesced Q6_K Batch GEMM (B=1..16 in ONE DRAM pass, 2x less LM Head BW at S=4..8!)
define internal float @q6k_sdot4_pair_idx(
    i32 %w_lo, i32 %w_hi, float %sc_lo, float %sc_hi,
    ptr addrspace(1) %x_i8, ptr addrspace(1) %x_sc,
    i64 %K64, i64 %nqb64, i32 %t, i32 %Bm1,
    i64 %kl64, i64 %kh64, i64 %qbl64, i64 %qbh64, float %acc) alwaysinline {
  %ok  = icmp ule i32 %t, %Bm1
  %tc  = select i1 %ok, i32 %t, i32 %Bm1
  %t64 = zext i32 %tc to i64
  %oi  = mul i64 %t64, %K64
  %os  = mul i64 %t64, %nqb64
  %xi  = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi
  %xs  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os
  %res = call float @q6k_sdot4_pair_one(i32 %w_lo, i32 %w_hi, float %sc_lo, float %sc_hi, ptr addrspace(1) %xi, ptr addrspace(1) %xs, i64 %kl64, i64 %kh64, i64 %qbl64, i64 %qbh64, float %acc)
  ret float %res
}

define amdgpu_kernel void @gemm_q6k_sdot4_batch_w32(
    ptr addrspace(1) noalias readonly %w_q6k,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias writeonly %y_batch,
    i32 %N,
    i32 %K,
    i32 %B) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %row0  = shl i32 %gid, 2
  %row   = add i32 %row0, %wave
  %in_n  = icmp ult i32 %row, %N
  br i1 %in_n, label %setup, label %exit

setup:
  %nblk    = lshr i32 %K, 8
  %nblk64  = zext i32 %nblk to i64
  %row_b   = mul i64 %nblk64, 210
  %row64   = zext i32 %row to i64
  %row_off = mul i64 %row64, %row_b
  %w_row   = getelementptr inbounds i8, ptr addrspace(1) %w_q6k, i64 %row_off

  %h       = lshr i32 %lane, 4
  %l_s3    = lshr i32 %lane, 3
  %pp      = and i32 %l_s3, 1
  %t       = and i32 %lane, 7
  %s_sub   = lshr i32 %t, 2
  %h64     = shl i32 %h, 6
  %p32     = shl i32 %pp, 5
  %t_mul4  = shl i32 %t, 2
  %ql_o0   = add i32 %h64, %p32
  %ql_off  = add i32 %ql_o0, %t_mul4
  %ql_o64  = zext i32 %ql_off to i64
  %h32     = shl i32 %h, 5
  %qh_o0   = add i32 %h32, %t_mul4
  %qh_off  = add i32 %qh_o0, 128
  %qh_o64  = zext i32 %qh_off to i64
  %h8      = shl i32 %h, 3
  %p2      = shl i32 %pp, 1
  %sc_o0   = add i32 %h8, %p2
  %sc_o1   = add i32 %sc_o0, %s_sub
  %sc_lo_o = add i32 %sc_o1, 192
  %sc_hi_o = add i32 %sc_lo_o, 4
  %scl_64  = zext i32 %sc_lo_o to i64
  %sch_64  = zext i32 %sc_hi_o to i64
  %sh_lo   = shl i32 %pp, 1
  %sh_hi   = add i32 %sh_lo, 4

  %k_h128  = shl i32 %h, 7
  %k_p32   = shl i32 %pp, 5
  %k_loc0  = add i32 %k_h128, %k_p32
  %k_loc   = add i32 %k_loc0, %t_mul4
  %qb_h4   = shl i32 %h, 2
  %qb_loc  = add i32 %qb_h4, %pp

  %K64     = zext i32 %K to i64
  %nqb     = lshr i32 %K, 5
  %nqb64   = zext i32 %nqb to i64
  %N64_b8  = zext i32 %N to i64
  %Bm1     = sub i32 %B, 1
  br label %b_outer

b_outer:
  %b_off = phi i32 [ 0, %setup ], [ %b_off_n, %b_outer_next ]
  %b_o_ok = icmp ult i32 %b_off, %B
  br i1 %b_o_ok, label %b8_cond, label %exit

b8_cond:
  %b8_b = phi i32 [ 0, %b_outer ], [ %b8_bn, %b8_body ]
  %b8_a0 = phi float [ 0.0, %b_outer ], [ %b8_n0, %b8_body ]
  %b8_a1 = phi float [ 0.0, %b_outer ], [ %b8_n1, %b8_body ]
  %b8_a2 = phi float [ 0.0, %b_outer ], [ %b8_n2, %b8_body ]
  %b8_a3 = phi float [ 0.0, %b_outer ], [ %b8_n3, %b8_body ]
  %b8_a4 = phi float [ 0.0, %b_outer ], [ %b8_n4, %b8_body ]
  %b8_a5 = phi float [ 0.0, %b_outer ], [ %b8_n5, %b8_body ]
  %b8_a6 = phi float [ 0.0, %b_outer ], [ %b8_n6, %b8_body ]
  %b8_a7 = phi float [ 0.0, %b_outer ], [ %b8_n7, %b8_body ]
  %b8_cmp = icmp ult i32 %b8_b, %nblk
  br i1 %b8_cmp, label %b8_body, label %b8_red

b8_body:
  %b8_b64 = zext i32 %b8_b to i64
  %b8_bo  = mul i64 %b8_b64, 210
  %b8_pb  = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %b8_bo
  %b8_pd  = getelementptr inbounds i8, ptr addrspace(1) %b8_pb, i64 208
  %b8_dhv = load half, ptr addrspace(1) %b8_pd, align 2
  %b8_df  = fpext half %b8_dhv to float
  %b8_pql = getelementptr inbounds i8, ptr addrspace(1) %b8_pb, i64 %ql_o64
  %b8_pqh = getelementptr inbounds i8, ptr addrspace(1) %b8_pb, i64 %qh_o64
  %b8_ql4 = load i32, ptr addrspace(1) %b8_pql, align 2
  %b8_qh4 = load i32, ptr addrspace(1) %b8_pqh, align 2
  %b8_psl = getelementptr inbounds i8, ptr addrspace(1) %b8_pb, i64 %scl_64
  %b8_psh = getelementptr inbounds i8, ptr addrspace(1) %b8_pb, i64 %sch_64
  %b8_slb = load i8, ptr addrspace(1) %b8_psl, align 1
  %b8_shb = load i8, ptr addrspace(1) %b8_psh, align 1
  %b8_sli = sext i8 %b8_slb to i32
  %b8_shi = sext i8 %b8_shb to i32
  %b8_slf = sitofp i32 %b8_sli to float
  %b8_shf = sitofp i32 %b8_shi to float
  %b8_dl  = fmul float %b8_df, %b8_slf
  %b8_dh  = fmul float %b8_df, %b8_shf
  %b8_qll = and i32 %b8_ql4, 252645135
  %b8_qlr = lshr i32 %b8_ql4, 4
  %b8_qlh = and i32 %b8_qlr, 252645135
  %b8_hl0 = lshr i32 %b8_qh4, %sh_lo
  %b8_hl1 = and i32 %b8_hl0, 50529027
  %b8_hl2 = shl i32 %b8_hl1, 4
  %b8_ulo = or i32 %b8_qll, %b8_hl2
  %b8_hh0 = lshr i32 %b8_qh4, %sh_hi
  %b8_hh1 = and i32 %b8_hh0, 50529027
  %b8_hh2 = shl i32 %b8_hh1, 4
  %b8_uhi = or i32 %b8_qlh, %b8_hh2
  %b8_wl  = call i32 @q6k_u6_to_s8x4(i32 %b8_ulo)
  %b8_wh  = call i32 @q6k_u6_to_s8x4(i32 %b8_uhi)
  %b8_kb  = shl i32 %b8_b, 8
  %b8_k32 = add i32 %b8_kb, %k_loc
  %b8_kl  = zext i32 %b8_k32 to i64
  %b8_kh  = add i64 %b8_kl, 64
  %b8_qb  = shl i32 %b8_b, 3
  %b8_q32 = add i32 %b8_qb, %qb_loc
  %b8_ql  = zext i32 %b8_q32 to i64
  %b8_qh  = add i64 %b8_ql, 2
  %bi0 = add i32 %b_off, 0
  %bi1 = add i32 %b_off, 1
  %bi2 = add i32 %b_off, 2
  %bi3 = add i32 %b_off, 3
  %bi4 = add i32 %b_off, 4
  %bi5 = add i32 %b_off, 5
  %bi6 = add i32 %b_off, 6
  %bi7 = add i32 %b_off, 7
  %b8_n0 = call float @q6k_sdot4_pair_idx(i32 %b8_wl, i32 %b8_wh, float %b8_dl, float %b8_dh, ptr addrspace(1) %x_i8, ptr addrspace(1) %x_sc, i64 %K64, i64 %nqb64, i32 %bi0, i32 %Bm1, i64 %b8_kl, i64 %b8_kh, i64 %b8_ql, i64 %b8_qh, float %b8_a0)
  %b8_n1 = call float @q6k_sdot4_pair_idx(i32 %b8_wl, i32 %b8_wh, float %b8_dl, float %b8_dh, ptr addrspace(1) %x_i8, ptr addrspace(1) %x_sc, i64 %K64, i64 %nqb64, i32 %bi1, i32 %Bm1, i64 %b8_kl, i64 %b8_kh, i64 %b8_ql, i64 %b8_qh, float %b8_a1)
  %b8_n2 = call float @q6k_sdot4_pair_idx(i32 %b8_wl, i32 %b8_wh, float %b8_dl, float %b8_dh, ptr addrspace(1) %x_i8, ptr addrspace(1) %x_sc, i64 %K64, i64 %nqb64, i32 %bi2, i32 %Bm1, i64 %b8_kl, i64 %b8_kh, i64 %b8_ql, i64 %b8_qh, float %b8_a2)
  %b8_n3 = call float @q6k_sdot4_pair_idx(i32 %b8_wl, i32 %b8_wh, float %b8_dl, float %b8_dh, ptr addrspace(1) %x_i8, ptr addrspace(1) %x_sc, i64 %K64, i64 %nqb64, i32 %bi3, i32 %Bm1, i64 %b8_kl, i64 %b8_kh, i64 %b8_ql, i64 %b8_qh, float %b8_a3)
  %b8_n4 = call float @q6k_sdot4_pair_idx(i32 %b8_wl, i32 %b8_wh, float %b8_dl, float %b8_dh, ptr addrspace(1) %x_i8, ptr addrspace(1) %x_sc, i64 %K64, i64 %nqb64, i32 %bi4, i32 %Bm1, i64 %b8_kl, i64 %b8_kh, i64 %b8_ql, i64 %b8_qh, float %b8_a4)
  %b8_n5 = call float @q6k_sdot4_pair_idx(i32 %b8_wl, i32 %b8_wh, float %b8_dl, float %b8_dh, ptr addrspace(1) %x_i8, ptr addrspace(1) %x_sc, i64 %K64, i64 %nqb64, i32 %bi5, i32 %Bm1, i64 %b8_kl, i64 %b8_kh, i64 %b8_ql, i64 %b8_qh, float %b8_a5)
  %b8_n6 = call float @q6k_sdot4_pair_idx(i32 %b8_wl, i32 %b8_wh, float %b8_dl, float %b8_dh, ptr addrspace(1) %x_i8, ptr addrspace(1) %x_sc, i64 %K64, i64 %nqb64, i32 %bi6, i32 %Bm1, i64 %b8_kl, i64 %b8_kh, i64 %b8_ql, i64 %b8_qh, float %b8_a6)
  %b8_n7 = call float @q6k_sdot4_pair_idx(i32 %b8_wl, i32 %b8_wh, float %b8_dl, float %b8_dh, ptr addrspace(1) %x_i8, ptr addrspace(1) %x_sc, i64 %K64, i64 %nqb64, i32 %bi7, i32 %Bm1, i64 %b8_kl, i64 %b8_kh, i64 %b8_ql, i64 %b8_qh, float %b8_a7)
  %b8_bn  = add i32 %b8_b, 1
  br label %b8_cond

b8_red:
  %b8_t0 = call float @wave32_sum_f32(float %b8_a0)
  %b8_t1 = call float @wave32_sum_f32(float %b8_a1)
  %b8_t2 = call float @wave32_sum_f32(float %b8_a2)
  %b8_t3 = call float @wave32_sum_f32(float %b8_a3)
  %b8_t4 = call float @wave32_sum_f32(float %b8_a4)
  %b8_t5 = call float @wave32_sum_f32(float %b8_a5)
  %b8_t6 = call float @wave32_sum_f32(float %b8_a6)
  %b8_t7 = call float @wave32_sum_f32(float %b8_a7)
  %b8_l0 = icmp eq i32 %lane, 0
  br i1 %b8_l0, label %b8_wr0, label %b_outer_next
b8_wr0:
  %bo64 = zext i32 %b_off to i64
  %by0  = mul i64 %bo64, %N64_b8
  %b8_yi0 = add i64 %by0, %row64
  br label %b_wloop
b_wloop:
  %wi   = phi i32 [ 0, %b8_wr0 ], [ %wi_n, %b_wnext ]
  %wb   = add nuw i32 %b_off, %wi
  %wok  = icmp ult i32 %wb, %B
  br i1 %wok, label %b_wdo, label %b_outer_next
b_wdo:
  %wc1 = icmp eq i32 %wi, 1
  %w1  = select i1 %wc1,  float %b8_t1,  float %b8_t0
  %wc2 = icmp eq i32 %wi, 2
  %w2  = select i1 %wc2,  float %b8_t2,  float %w1
  %wc3 = icmp eq i32 %wi, 3
  %w3  = select i1 %wc3,  float %b8_t3,  float %w2
  %wc4 = icmp eq i32 %wi, 4
  %w4  = select i1 %wc4,  float %b8_t4,  float %w3
  %wc5 = icmp eq i32 %wi, 5
  %w5  = select i1 %wc5,  float %b8_t5,  float %w4
  %wc6 = icmp eq i32 %wi, 6
  %w6  = select i1 %wc6,  float %b8_t6,  float %w5
  %wc7 = icmp eq i32 %wi, 7
  %wv  = select i1 %wc7,  float %b8_t7,  float %w6
  %wi64 = zext i32 %wi to i64
  %wyo0 = mul nuw i64 %wi64, %N64_b8
  %wyo  = add nuw i64 %b8_yi0, %wyo0
  %wpy  = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %wyo
  store float %wv, ptr addrspace(1) %wpy, align 4
  br label %b_wnext
b_wnext:
  %wi_n = add nuw i32 %wi, 1
  %wlc  = icmp ult i32 %wi_n, 8
  br i1 %wlc, label %b_wloop, label %b_outer_next, !llvm.loop !0

b_outer_next:
  %b_off_n = add i32 %b_off, 8
  br label %b_outer

exit:
  ret void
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

; Stage 9B-2a: 128-bit 2-Lane-Per-Block Q8_0 Batch GEMM (B=2..8) using 4x chained v_dot4_i32_iu8!
; Each lane loads 16B (<4 x i32>) of W & X -> 4x fewer x_sc/df loads, 4x fewer sitofp/fma, 512B/wave!
; Grid: ((N+3)/4) * 128, WG: 128
define amdgpu_kernel void @gemm_q8_0_sdot4_batch_w32(
    ptr addrspace(1) noalias readonly %w_q8,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias writeonly %y_batch,
    i32 %N,
    i32 %K,
    i32 %B) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %row0  = shl i32 %gid, 2
  %row   = add i32 %row0, %wave
  %in_n  = icmp ult i32 %row, %N
  br i1 %in_n, label %setup, label %exit

setup:
  %nblk    = lshr i32 %K, 5
  %nblk64  = zext i32 %nblk to i64
  %row_b   = mul i64 %nblk64, 34
  %row64   = zext i32 %row to i64
  %row_off = mul i64 %row64, %row_b
  %w_row   = getelementptr inbounds i8, ptr addrspace(1) %w_q8, i64 %row_off
  %sub_blk = lshr i32 %lane, 1 ; 0..15 (16 Q8_0 blocks/wave!)
  %sub_ln  = and i32 %lane, 1  ; 0..1  (16 bytes/lane!)
  %q_off16 = shl i32 %sub_ln, 4
  %q_off   = add i32 %q_off16, 2
  %q_off64 = zext i32 %q_off to i64

  %K64 = zext i32 %K to i64
  %Bm1 = sub i32 %B, 1
  %c1 = icmp ult i32 1, %B
  %b1i = select i1 %c1, i32 1, i32 %Bm1
  %b1 = zext i32 %b1i to i64
  %c2 = icmp ult i32 2, %B
  %b2i = select i1 %c2, i32 2, i32 %Bm1
  %b2 = zext i32 %b2i to i64
  %c3 = icmp ult i32 3, %B
  %b3i = select i1 %c3, i32 3, i32 %Bm1
  %b3 = zext i32 %b3i to i64
  %c4 = icmp ult i32 4, %B
  %b4i = select i1 %c4, i32 4, i32 %Bm1
  %b4 = zext i32 %b4i to i64
  %c5 = icmp ult i32 5, %B
  %b5i = select i1 %c5, i32 5, i32 %Bm1
  %b5 = zext i32 %b5i to i64
  %c6 = icmp ult i32 6, %B
  %b6i = select i1 %c6, i32 6, i32 %Bm1
  %b6 = zext i32 %b6i to i64
  %c7 = icmp ult i32 7, %B
  %b7i = select i1 %c7, i32 7, i32 %Bm1
  %b7 = zext i32 %b7i to i64

  %oi1 = mul i64 %b1, %K64
  %xi1 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi1
  %os1 = mul i64 %b1, %nblk64
  %xs1 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os1
  %oi2 = mul i64 %b2, %K64
  %xi2 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi2
  %os2 = mul i64 %b2, %nblk64
  %xs2 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os2
  %oi3 = mul i64 %b3, %K64
  %xi3 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi3
  %os3 = mul i64 %b3, %nblk64
  %xs3 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os3
  %oi4 = mul i64 %b4, %K64
  %xi4 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi4
  %os4 = mul i64 %b4, %nblk64
  %xs4 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os4
  %oi5 = mul i64 %b5, %K64
  %xi5 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi5
  %os5 = mul i64 %b5, %nblk64
  %xs5 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os5
  %oi6 = mul i64 %b6, %K64
  %xi6 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi6
  %os6 = mul i64 %b6, %nblk64
  %xs6 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os6
  %oi7 = mul i64 %b7, %K64
  %xi7 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi7
  %os7 = mul i64 %b7, %nblk64
  %xs7 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os7
  br label %loop_cond

loop_cond:
  %b   = phi i32 [ %sub_blk, %setup ], [ %b_next, %loop_body ]
  %a0  = phi float [ 0.0, %setup ], [ %a0_n, %loop_body ]
  %a1  = phi float [ 0.0, %setup ], [ %a1_n, %loop_body ]
  %a2  = phi float [ 0.0, %setup ], [ %a2_n, %loop_body ]
  %a3  = phi float [ 0.0, %setup ], [ %a3_n, %loop_body ]
  %a4  = phi float [ 0.0, %setup ], [ %a4_n, %loop_body ]
  %a5  = phi float [ 0.0, %setup ], [ %a5_n, %loop_body ]
  %a6  = phi float [ 0.0, %setup ], [ %a6_n, %loop_body ]
  %a7  = phi float [ 0.0, %setup ], [ %a7_n, %loop_body ]
  %cmp = icmp ult i32 %b, %nblk
  br i1 %cmp, label %loop_body, label %reduce

loop_body:
  %b64  = zext i32 %b to i64
  %boff = mul i64 %b64, 34
  %pb   = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  %dh   = load half, ptr addrspace(1) %pb, align 2
  %df   = fpext half %dh to float
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %q_off64
  %w16  = load <4 x i32>, ptr addrspace(1) %pq, align 2

  %k_base = shl i32 %b, 5
  %k_idx  = add i32 %k_base, %q_off16
  %k64    = zext i32 %k_idx to i64

  %a0_n = call float @q8_sdot4_one(<4 x i32> %w16, float %df, ptr addrspace(1) %x_i8, ptr addrspace(1) %x_sc, i64 %k64, i64 %b64, float %a0)
  %a1_n = call float @q8_sdot4_one(<4 x i32> %w16, float %df, ptr addrspace(1) %xi1,  ptr addrspace(1) %xs1,  i64 %k64, i64 %b64, float %a1)
  %a2_n = call float @q8_sdot4_one(<4 x i32> %w16, float %df, ptr addrspace(1) %xi2,  ptr addrspace(1) %xs2,  i64 %k64, i64 %b64, float %a2)
  %a3_n = call float @q8_sdot4_one(<4 x i32> %w16, float %df, ptr addrspace(1) %xi3,  ptr addrspace(1) %xs3,  i64 %k64, i64 %b64, float %a3)
  %a4_n = call float @q8_sdot4_one(<4 x i32> %w16, float %df, ptr addrspace(1) %xi4,  ptr addrspace(1) %xs4,  i64 %k64, i64 %b64, float %a4)
  %a5_n = call float @q8_sdot4_one(<4 x i32> %w16, float %df, ptr addrspace(1) %xi5,  ptr addrspace(1) %xs5,  i64 %k64, i64 %b64, float %a5)
  %a6_n = call float @q8_sdot4_one(<4 x i32> %w16, float %df, ptr addrspace(1) %xi6,  ptr addrspace(1) %xs6,  i64 %k64, i64 %b64, float %a6)
  %a7_n = call float @q8_sdot4_one(<4 x i32> %w16, float %df, ptr addrspace(1) %xi7,  ptr addrspace(1) %xs7,  i64 %k64, i64 %b64, float %a7)

  %b_next = add i32 %b, 16
  br label %loop_cond

reduce:
  %t0 = call float @wave32_sum_f32(float %a0)
  %t1 = call float @wave32_sum_f32(float %a1)
  %t2 = call float @wave32_sum_f32(float %a2)
  %t3 = call float @wave32_sum_f32(float %a3)
  %t4 = call float @wave32_sum_f32(float %a4)
  %t5 = call float @wave32_sum_f32(float %a5)
  %t6 = call float @wave32_sum_f32(float %a6)
  %t7 = call float @wave32_sum_f32(float %a7)
  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %wr0, label %exit

wr0:
  %N64 = zext i32 %N to i64
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %row64
  store float %t0, ptr addrspace(1) %py0, align 4
  br i1 %c1, label %wr1, label %exit
wr1:
  %y1i = add i64 %row64, %N64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %y1i
  store float %t1, ptr addrspace(1) %py1, align 4
  br i1 %c2, label %wr2, label %exit
wr2:
  %y2i = add i64 %y1i, %N64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %y2i
  store float %t2, ptr addrspace(1) %py2, align 4
  br i1 %c3, label %wr3, label %exit
wr3:
  %y3i = add i64 %y2i, %N64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %y3i
  store float %t3, ptr addrspace(1) %py3, align 4
  br i1 %c4, label %wr4, label %exit
wr4:
  %y4i = add i64 %y3i, %N64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %y4i
  store float %t4, ptr addrspace(1) %py4, align 4
  br i1 %c5, label %wr5, label %exit
wr5:
  %y5i = add i64 %y4i, %N64
  %py5 = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %y5i
  store float %t5, ptr addrspace(1) %py5, align 4
  br i1 %c6, label %wr6, label %exit
wr6:
  %y6i = add i64 %y5i, %N64
  %py6 = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %y6i
  store float %t6, ptr addrspace(1) %py6, align 4
  br i1 %c7, label %wr7, label %exit
wr7:
  %y7i = add i64 %y6i, %N64
  %py7 = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %y7i
  store float %t7, ptr addrspace(1) %py7, align 4
  br label %exit

exit:
  ret void
}

; Stage 9B-2b: Wide-K Q8_0 Batch GEMM (B=2..8) using v_dot4_i32_iu8 (4 waves = 1 row/WG!)
; Saturates all 40 CUs on N <= 512 (hc_down N=260 K=8192 -> 260 WGs instead of 65!)
; Grid: N * 128, WG: 128
@lds_sdot4_wide = internal addrspace(3) global [32 x float] undef, align 16

define amdgpu_kernel void @gemm_q8_0_sdot4_wide_batch_w32(
    ptr addrspace(1) noalias readonly %w_q8,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias writeonly %y_batch,
    i32 %N,
    i32 %K,
    i32 %B) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %row   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %in_n  = icmp ult i32 %row, %N
  br i1 %in_n, label %setup, label %exit

setup:
  %nblk    = lshr i32 %K, 5
  %nblk64  = zext i32 %nblk to i64
  %row_b   = mul i64 %nblk64, 34
  %row64   = zext i32 %row to i64
  %row_off = mul i64 %row64, %row_b
  %w_row   = getelementptr inbounds i8, ptr addrspace(1) %w_q8, i64 %row_off
  %sub_blk = lshr i32 %lane, 1 ; 0..15 (16 blocks/wave -> 64 blocks/WG!)
  %w16_blk = shl i32 %wave, 4
  %b_init  = add i32 %w16_blk, %sub_blk
  %sub_ln  = and i32 %lane, 1
  %q_off16 = shl i32 %sub_ln, 4
  %q_off   = add i32 %q_off16, 2
  %q_off64 = zext i32 %q_off to i64

  %K64 = zext i32 %K to i64
  %Bm1 = sub i32 %B, 1
  %c1 = icmp ult i32 1, %B
  %b1i = select i1 %c1, i32 1, i32 %Bm1
  %b1 = zext i32 %b1i to i64
  %c2 = icmp ult i32 2, %B
  %b2i = select i1 %c2, i32 2, i32 %Bm1
  %b2 = zext i32 %b2i to i64
  %c3 = icmp ult i32 3, %B
  %b3i = select i1 %c3, i32 3, i32 %Bm1
  %b3 = zext i32 %b3i to i64
  %c4 = icmp ult i32 4, %B
  %b4i = select i1 %c4, i32 4, i32 %Bm1
  %b4 = zext i32 %b4i to i64
  %c5 = icmp ult i32 5, %B
  %b5i = select i1 %c5, i32 5, i32 %Bm1
  %b5 = zext i32 %b5i to i64
  %c6 = icmp ult i32 6, %B
  %b6i = select i1 %c6, i32 6, i32 %Bm1
  %b6 = zext i32 %b6i to i64
  %c7 = icmp ult i32 7, %B
  %b7i = select i1 %c7, i32 7, i32 %Bm1
  %b7 = zext i32 %b7i to i64

  %oi1 = mul i64 %b1, %K64
  %xi1 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi1
  %os1 = mul i64 %b1, %nblk64
  %xs1 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os1
  %oi2 = mul i64 %b2, %K64
  %xi2 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi2
  %os2 = mul i64 %b2, %nblk64
  %xs2 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os2
  %oi3 = mul i64 %b3, %K64
  %xi3 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi3
  %os3 = mul i64 %b3, %nblk64
  %xs3 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os3
  %oi4 = mul i64 %b4, %K64
  %xi4 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi4
  %os4 = mul i64 %b4, %nblk64
  %xs4 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os4
  %oi5 = mul i64 %b5, %K64
  %xi5 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi5
  %os5 = mul i64 %b5, %nblk64
  %xs5 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os5
  %oi6 = mul i64 %b6, %K64
  %xi6 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi6
  %os6 = mul i64 %b6, %nblk64
  %xs6 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os6
  %oi7 = mul i64 %b7, %K64
  %xi7 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi7
  %os7 = mul i64 %b7, %nblk64
  %xs7 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os7
  br label %loop_cond

loop_cond:
  %b   = phi i32 [ %b_init, %setup ], [ %b_next, %loop_body ]
  %a0  = phi float [ 0.0, %setup ], [ %a0_n, %loop_body ]
  %a1  = phi float [ 0.0, %setup ], [ %a1_n, %loop_body ]
  %a2  = phi float [ 0.0, %setup ], [ %a2_n, %loop_body ]
  %a3  = phi float [ 0.0, %setup ], [ %a3_n, %loop_body ]
  %a4  = phi float [ 0.0, %setup ], [ %a4_n, %loop_body ]
  %a5  = phi float [ 0.0, %setup ], [ %a5_n, %loop_body ]
  %a6  = phi float [ 0.0, %setup ], [ %a6_n, %loop_body ]
  %a7  = phi float [ 0.0, %setup ], [ %a7_n, %loop_body ]
  %cmp = icmp ult i32 %b, %nblk
  br i1 %cmp, label %loop_body, label %reduce

loop_body:
  %b64  = zext i32 %b to i64
  %boff = mul i64 %b64, 34
  %pb   = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  %dh   = load half, ptr addrspace(1) %pb, align 2
  %df   = fpext half %dh to float
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %q_off64
  %w16  = load <4 x i32>, ptr addrspace(1) %pq, align 2

  %k_base = shl i32 %b, 5
  %k_idx  = add i32 %k_base, %q_off16
  %k64    = zext i32 %k_idx to i64

  %a0_n = call float @q8_sdot4_one(<4 x i32> %w16, float %df, ptr addrspace(1) %x_i8, ptr addrspace(1) %x_sc, i64 %k64, i64 %b64, float %a0)
  %a1_n = call float @q8_sdot4_one(<4 x i32> %w16, float %df, ptr addrspace(1) %xi1,  ptr addrspace(1) %xs1,  i64 %k64, i64 %b64, float %a1)
  %a2_n = call float @q8_sdot4_one(<4 x i32> %w16, float %df, ptr addrspace(1) %xi2,  ptr addrspace(1) %xs2,  i64 %k64, i64 %b64, float %a2)
  %a3_n = call float @q8_sdot4_one(<4 x i32> %w16, float %df, ptr addrspace(1) %xi3,  ptr addrspace(1) %xs3,  i64 %k64, i64 %b64, float %a3)
  %a4_n = call float @q8_sdot4_one(<4 x i32> %w16, float %df, ptr addrspace(1) %xi4,  ptr addrspace(1) %xs4,  i64 %k64, i64 %b64, float %a4)
  %a5_n = call float @q8_sdot4_one(<4 x i32> %w16, float %df, ptr addrspace(1) %xi5,  ptr addrspace(1) %xs5,  i64 %k64, i64 %b64, float %a5)
  %a6_n = call float @q8_sdot4_one(<4 x i32> %w16, float %df, ptr addrspace(1) %xi6,  ptr addrspace(1) %xs6,  i64 %k64, i64 %b64, float %a6)
  %a7_n = call float @q8_sdot4_one(<4 x i32> %w16, float %df, ptr addrspace(1) %xi7,  ptr addrspace(1) %xs7,  i64 %k64, i64 %b64, float %a7)

  %b_next = add i32 %b, 64
  br label %loop_cond

reduce:
  %t0 = call float @wave32_sum_f32(float %a0)
  %t1 = call float @wave32_sum_f32(float %a1)
  %t2 = call float @wave32_sum_f32(float %a2)
  %t3 = call float @wave32_sum_f32(float %a3)
  %t4 = call float @wave32_sum_f32(float %a4)
  %t5 = call float @wave32_sum_f32(float %a5)
  %t6 = call float @wave32_sum_f32(float %a6)
  %t7 = call float @wave32_sum_f32(float %a7)
  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %st_lds, label %sync_lds

st_lds:
  %w8 = shl i32 %wave, 3
  %l0 = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_sdot4_wide, i32 0, i32 %w8
  %i1 = add i32 %w8, 1
  %l1 = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_sdot4_wide, i32 0, i32 %i1
  %i2 = add i32 %w8, 2
  %l2 = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_sdot4_wide, i32 0, i32 %i2
  %i3 = add i32 %w8, 3
  %l3 = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_sdot4_wide, i32 0, i32 %i3
  %i4 = add i32 %w8, 4
  %l4 = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_sdot4_wide, i32 0, i32 %i4
  %i5 = add i32 %w8, 5
  %l5 = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_sdot4_wide, i32 0, i32 %i5
  %i6 = add i32 %w8, 6
  %l6 = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_sdot4_wide, i32 0, i32 %i6
  %i7 = add i32 %w8, 7
  %l7 = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_sdot4_wide, i32 0, i32 %i7
  store float %t0, ptr addrspace(3) %l0, align 4
  store float %t1, ptr addrspace(3) %l1, align 4
  store float %t2, ptr addrspace(3) %l2, align 4
  store float %t3, ptr addrspace(3) %l3, align 4
  store float %t4, ptr addrspace(3) %l4, align 4
  store float %t5, ptr addrspace(3) %l5, align 4
  store float %t6, ptr addrspace(3) %l6, align 4
  store float %t7, ptr addrspace(3) %l7, align 4
  br label %sync_lds

sync_lds:
  call void @wg_barrier_gemv()
  %is_wr = icmp ult i32 %tid, %B
  br i1 %is_wr, label %wr_out, label %exit

wr_out:
  %p0  = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_sdot4_wide, i32 0, i32 %tid
  %t8  = add i32 %tid, 8
  %p1  = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_sdot4_wide, i32 0, i32 %t8
  %t16 = add i32 %tid, 16
  %p2  = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_sdot4_wide, i32 0, i32 %t16
  %t24 = add i32 %tid, 24
  %p3  = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_sdot4_wide, i32 0, i32 %t24
  %v0  = load float, ptr addrspace(3) %p0, align 4
  %v1  = load float, ptr addrspace(3) %p1, align 4
  %v2  = load float, ptr addrspace(3) %p2, align 4
  %v3  = load float, ptr addrspace(3) %p3, align 4
  %s01 = fadd float %v0, %v1
  %s23 = fadd float %v2, %v3
  %sum = fadd float %s01, %s23
  %N64 = zext i32 %N to i64
  %t64 = zext i32 %tid to i64
  %bo  = mul i64 %t64, %N64
  %yi  = add i64 %bo, %row64
  %py  = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %yi
  store float %sum, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}


; ---------- 21. Track B2: Native RDNA 3.5 v_dot4_i32_iu8 (sudot4) Q4_K Batched GEMM (B=1..8, 4x faster DFlash2 5L!) ----------
; Grid: ((N+3)/4) * 128, WG: 128 (4 Wave32s = 4 rows/WG; each lane processes 8 weights/superblock via sudot4!)
define internal float @q4k_sdot4_tok(
    float %acc, i32 %ql, i32 %qh, float %sc0, float %mn0, float %sc1, float %mn1,
    ptr addrspace(1) %xi_base, ptr addrspace(1) %xs_base, i64 %k_off, i64 %qb_off) alwaysinline {
  %pl  = getelementptr inbounds i8, ptr addrspace(1) %xi_base, i64 %k_off
  %ph  = getelementptr inbounds i8, ptr addrspace(1) %pl, i64 32
  %xl  = load i32, ptr addrspace(1) %pl, align 4
  %xh  = load i32, ptr addrspace(1) %ph, align 4
  %psl = getelementptr inbounds float, ptr addrspace(1) %xs_base, i64 %qb_off
  %psh = getelementptr inbounds float, ptr addrspace(1) %psl, i64 1
  %xsl = load float, ptr addrspace(1) %psl, align 4
  %xsh = load float, ptr addrspace(1) %psh, align 4
  %dl  = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %ql,       i1 true, i32 %xl, i32 0, i1 false)
  %sl  = call i32 @llvm.amdgcn.sudot4(i1 false, i32 16843009,  i1 true, i32 %xl, i32 0, i1 false)
  %dh  = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %qh,       i1 true, i32 %xh, i32 0, i1 false)
  %sh  = call i32 @llvm.amdgcn.sudot4(i1 false, i32 16843009,  i1 true, i32 %xh, i32 0, i1 false)
  %dlf = sitofp i32 %dl to float
  %slf = sitofp i32 %sl to float
  %dhf = sitofp i32 %dh to float
  %shf = sitofp i32 %sh to float
  %ml0 = fmul float %sc0, %dlf
  %ml  = call float @llvm.fma.f32(float %mn0, float %slf, float %ml0)
  %mh0 = fmul float %sc1, %dhf
  %mh  = call float @llvm.fma.f32(float %mn1, float %shf, float %mh0)
  %a1  = call float @llvm.fma.f32(float %ml, float %xsl, float %acc)
  %a2  = call float @llvm.fma.f32(float %mh, float %xsh, float %a1)
  ret float %a2
}

define amdgpu_kernel void @gemm_q4k_sdot4_batch_w32(
    ptr addrspace(1) noalias readonly %w_q4k,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias writeonly %y_batch,
    i32 %N,
    i32 %K,
    i32 %B) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %row0  = shl i32 %gid, 2
  %row   = add i32 %row0, %wave
  %in_n  = icmp ult i32 %row, %N
  br i1 %in_n, label %setup, label %exit

setup:
  %nblk    = lshr i32 %K, 8
  %nblk64  = zext i32 %nblk to i64
  %row_b   = mul i64 %nblk64, 144
  %row64   = zext i32 %row to i64
  %row_off = mul i64 %row64, %row_b
  %w_row   = getelementptr inbounds i8, ptr addrspace(1) %w_q4k, i64 %row_off

  %g       = lshr i32 %lane, 3       ; 0..3
  %t       = and i32 %lane, 7        ; 0..7
  %j0      = shl i32 %g, 1           ; 0, 2, 4, 6
  %j1      = or i32 %j0, 1           ; 1, 3, 5, 7
  %lt2     = icmp ult i32 %g, 2
  %j0_64   = zext i32 %j0 to i64
  %j1_64   = zext i32 %j1 to i64
  %g32     = shl i32 %g, 5
  %t4      = shl i32 %t, 2
  %qs_loc0 = add i32 %g32, %t4
  %qs_loc  = add i32 %qs_loc0, 16
  %qs_o64  = zext i32 %qs_loc to i64
  %g64     = shl i32 %g, 6
  %k_loc   = add i32 %g64, %t4       ; 64*g + 4*t
  %kloc64  = zext i32 %k_loc to i64
  %qbloc64 = zext i32 %j0 to i64     ; 2*g

  %K64     = zext i32 %K to i64
  %nqb     = lshr i32 %K, 5
  %nqb64   = zext i32 %nqb to i64
  %Bm1     = sub i32 %B, 1
  %c1 = icmp ult i32 1, %B
  %b1i = select i1 %c1, i32 1, i32 %Bm1
  %b1 = zext i32 %b1i to i64
  %c2 = icmp ult i32 2, %B
  %b2i = select i1 %c2, i32 2, i32 %Bm1
  %b2 = zext i32 %b2i to i64
  %c3 = icmp ult i32 3, %B
  %b3i = select i1 %c3, i32 3, i32 %Bm1
  %b3 = zext i32 %b3i to i64
  %c4 = icmp ult i32 4, %B
  %b4i = select i1 %c4, i32 4, i32 %Bm1
  %b4 = zext i32 %b4i to i64
  %c5 = icmp ult i32 5, %B
  %b5i = select i1 %c5, i32 5, i32 %Bm1
  %b5 = zext i32 %b5i to i64
  %c6 = icmp ult i32 6, %B
  %b6i = select i1 %c6, i32 6, i32 %Bm1
  %b6 = zext i32 %b6i to i64
  %c7 = icmp ult i32 7, %B
  %b7i = select i1 %c7, i32 7, i32 %Bm1
  %b7 = zext i32 %b7i to i64

  %oi1 = mul i64 %b1, %K64
  %xi1 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi1
  %os1 = mul i64 %b1, %nqb64
  %xs1 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os1
  %oi2 = mul i64 %b2, %K64
  %xi2 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi2
  %os2 = mul i64 %b2, %nqb64
  %xs2 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os2
  %oi3 = mul i64 %b3, %K64
  %xi3 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi3
  %os3 = mul i64 %b3, %nqb64
  %xs3 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os3
  %oi4 = mul i64 %b4, %K64
  %xi4 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi4
  %os4 = mul i64 %b4, %nqb64
  %xs4 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os4
  %oi5 = mul i64 %b5, %K64
  %xi5 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi5
  %os5 = mul i64 %b5, %nqb64
  %xs5 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os5
  %oi6 = mul i64 %b6, %K64
  %xi6 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi6
  %os6 = mul i64 %b6, %nqb64
  %xs6 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os6
  %oi7 = mul i64 %b7, %K64
  %xi7 = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %oi7
  %os7 = mul i64 %b7, %nqb64
  %xs7 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %os7
  br label %blk_loop

blk_loop:
  %b   = phi i32 [ 0, %setup ], [ %b_next, %got_sc ]
  %a0  = phi float [ 0.0, %setup ], [ %a0_n, %got_sc ]
  %a1  = phi float [ 0.0, %setup ], [ %a1_n, %got_sc ]
  %a2  = phi float [ 0.0, %setup ], [ %a2_n, %got_sc ]
  %a3  = phi float [ 0.0, %setup ], [ %a3_n, %got_sc ]
  %a4  = phi float [ 0.0, %setup ], [ %a4_n, %got_sc ]
  %a5  = phi float [ 0.0, %setup ], [ %a5_n, %got_sc ]
  %a6  = phi float [ 0.0, %setup ], [ %a6_n, %got_sc ]
  %a7  = phi float [ 0.0, %setup ], [ %a7_n, %got_sc ]
  %cb  = icmp ult i32 %b, %nblk
  br i1 %cb, label %blk_body, label %reduce

blk_body:
  %b64  = zext i32 %b to i64
  %boff = mul i64 %b64, 144
  %pb   = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  %dh   = load half, ptr addrspace(1) %pb, align 2
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 2
  %dmh  = load half, ptr addrspace(1) %pdm, align 2
  %df   = fpext half %dh to float
  %dmf  = fpext half %dmh to float
  %ndmf = fneg float %dmf
  br i1 %lt2, label %lo_sc, label %hi_sc

lo_sc:
  %od0 = add i64 %j0_64, 4
  %om0 = add i64 %j0_64, 8
  %od1 = add i64 %j1_64, 4
  %om1 = add i64 %j1_64, 8
  %pd0l = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %od0
  %pm0l = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %om0
  %pd1l = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %od1
  %pm1l = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %om1
  %bd0l = load i8, ptr addrspace(1) %pd0l, align 1
  %bm0l = load i8, ptr addrspace(1) %pm0l, align 1
  %bd1l = load i8, ptr addrspace(1) %pd1l, align 1
  %bm1l = load i8, ptr addrspace(1) %pm1l, align 1
  %sd0l = and i8 %bd0l, 63
  %sm0l = and i8 %bm0l, 63
  %sd1l = and i8 %bd1l, 63
  %sm1l = and i8 %bm1l, 63
  %id0l = zext i8 %sd0l to i32
  %im0l = zext i8 %sm0l to i32
  %id1l = zext i8 %sd1l to i32
  %im1l = zext i8 %sm1l to i32
  br label %got_sc

hi_sc:
  %op4_0 = add i64 %j0_64, 8
  %oz0   = add i64 %j0_64, 4
  %op4_1 = add i64 %j1_64, 8
  %oz1   = add i64 %j1_64, 4
  %pp4_0 = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %op4_0
  %pm4_0 = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %j0_64
  %pz0   = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %oz0
  %pp4_1 = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %op4_1
  %pm4_1 = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %j1_64
  %pz1   = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %oz1
  %bp4_0b = load i8, ptr addrspace(1) %pp4_0, align 1
  %bm4_0b = load i8, ptr addrspace(1) %pm4_0, align 1
  %bz0_b  = load i8, ptr addrspace(1) %pz0,   align 1
  %bp4_1b = load i8, ptr addrspace(1) %pp4_1, align 1
  %bm4_1b = load i8, ptr addrspace(1) %pm4_1, align 1
  %bz1_b  = load i8, ptr addrspace(1) %pz1,   align 1
  %bp4_0  = zext i8 %bp4_0b to i32
  %bm4_0  = zext i8 %bm4_0b to i32
  %bz0    = zext i8 %bz0_b  to i32
  %bp4_1  = zext i8 %bp4_1b to i32
  %bm4_1  = zext i8 %bm4_1b to i32
  %bz1    = zext i8 %bz1_b  to i32
  %d0_lo  = and i32 %bp4_0, 15
  %d0_hi  = lshr i32 %bm4_0, 6
  %d0_hs  = shl i32 %d0_hi, 4
  %id0h   = or i32 %d0_lo, %d0_hs
  %m0_lo  = lshr i32 %bp4_0, 4
  %m0_hi  = lshr i32 %bz0, 6
  %m0_hs  = shl i32 %m0_hi, 4
  %im0h   = or i32 %m0_lo, %m0_hs
  %d1_lo  = and i32 %bp4_1, 15
  %d1_hi  = lshr i32 %bm4_1, 6
  %d1_hs  = shl i32 %d1_hi, 4
  %id1h   = or i32 %d1_lo, %d1_hs
  %m1_lo  = lshr i32 %bp4_1, 4
  %m1_hi  = lshr i32 %bz1, 6
  %m1_hs  = shl i32 %m1_hi, 4
  %im1h   = or i32 %m1_lo, %m1_hs
  br label %got_sc

got_sc:
  %id0 = phi i32 [ %id0l, %lo_sc ], [ %id0h, %hi_sc ]
  %im0 = phi i32 [ %im0l, %lo_sc ], [ %im0h, %hi_sc ]
  %id1 = phi i32 [ %id1l, %lo_sc ], [ %id1h, %hi_sc ]
  %im1 = phi i32 [ %im1l, %lo_sc ], [ %im1h, %hi_sc ]
  %fd0 = uitofp i32 %id0 to float
  %fm0 = uitofp i32 %im0 to float
  %fd1 = uitofp i32 %id1 to float
  %fm1 = uitofp i32 %im1 to float
  %sc0 = fmul float %df, %fd0
  %mn0 = fmul float %ndmf, %fm0
  %sc1 = fmul float %df, %fd1
  %mn1 = fmul float %ndmf, %fm1

  %pqs = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %qs_o64
  %q4  = load i32, ptr addrspace(1) %pqs, align 4
  %ql  = and i32 %q4, 252645135
  %q4r = lshr i32 %q4, 4
  %qh  = and i32 %q4r, 252645135

  %k_b  = shl i64 %b64, 8
  %k_o  = add i64 %k_b, %kloc64
  %qb_b = shl i64 %b64, 3
  %qb_o = add i64 %qb_b, %qbloc64

  %a0_n = call float @q4k_sdot4_tok(float %a0, i32 %ql, i32 %qh, float %sc0, float %mn0, float %sc1, float %mn1, ptr addrspace(1) %x_i8, ptr addrspace(1) %x_sc, i64 %k_o, i64 %qb_o)
  %a1_n = call float @q4k_sdot4_tok(float %a1, i32 %ql, i32 %qh, float %sc0, float %mn0, float %sc1, float %mn1, ptr addrspace(1) %xi1,  ptr addrspace(1) %xs1,  i64 %k_o, i64 %qb_o)
  %a2_n = call float @q4k_sdot4_tok(float %a2, i32 %ql, i32 %qh, float %sc0, float %mn0, float %sc1, float %mn1, ptr addrspace(1) %xi2,  ptr addrspace(1) %xs2,  i64 %k_o, i64 %qb_o)
  %a3_n = call float @q4k_sdot4_tok(float %a3, i32 %ql, i32 %qh, float %sc0, float %mn0, float %sc1, float %mn1, ptr addrspace(1) %xi3,  ptr addrspace(1) %xs3,  i64 %k_o, i64 %qb_o)
  %a4_n = call float @q4k_sdot4_tok(float %a4, i32 %ql, i32 %qh, float %sc0, float %mn0, float %sc1, float %mn1, ptr addrspace(1) %xi4,  ptr addrspace(1) %xs4,  i64 %k_o, i64 %qb_o)
  %a5_n = call float @q4k_sdot4_tok(float %a5, i32 %ql, i32 %qh, float %sc0, float %mn0, float %sc1, float %mn1, ptr addrspace(1) %xi5,  ptr addrspace(1) %xs5,  i64 %k_o, i64 %qb_o)
  %a6_n = call float @q4k_sdot4_tok(float %a6, i32 %ql, i32 %qh, float %sc0, float %mn0, float %sc1, float %mn1, ptr addrspace(1) %xi6,  ptr addrspace(1) %xs6,  i64 %k_o, i64 %qb_o)
  %a7_n = call float @q4k_sdot4_tok(float %a7, i32 %ql, i32 %qh, float %sc0, float %mn0, float %sc1, float %mn1, ptr addrspace(1) %xi7,  ptr addrspace(1) %xs7,  i64 %k_o, i64 %qb_o)

  %b_next = add i32 %b, 1
  br label %blk_loop

reduce:
  %s0 = call float @wave32_sum_f32(float %a0)
  %s1 = call float @wave32_sum_f32(float %a1)
  %s2 = call float @wave32_sum_f32(float %a2)
  %s3 = call float @wave32_sum_f32(float %a3)
  %s4 = call float @wave32_sum_f32(float %a4)
  %s5 = call float @wave32_sum_f32(float %a5)
  %s6 = call float @wave32_sum_f32(float %a6)
  %s7 = call float @wave32_sum_f32(float %a7)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %st0, label %exit

st0:
  %N64 = zext i32 %N to i64
  %p0 = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %row64
  store float %s0, ptr addrspace(1) %p0, align 4
  br i1 %c1, label %st1, label %exit
st1:
  %o1 = add i64 %N64, %row64
  %p1 = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %o1
  store float %s1, ptr addrspace(1) %p1, align 4
  br i1 %c2, label %st2, label %exit
st2:
  %n2 = shl i64 %N64, 1
  %o2 = add i64 %n2, %row64
  %p2 = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %o2
  store float %s2, ptr addrspace(1) %p2, align 4
  br i1 %c3, label %st3, label %exit
st3:
  %n3 = mul i64 %N64, 3
  %o3 = add i64 %n3, %row64
  %p3 = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %o3
  store float %s3, ptr addrspace(1) %p3, align 4
  br i1 %c4, label %st4, label %exit
st4:
  %n4 = shl i64 %N64, 2
  %o4 = add i64 %n4, %row64
  %p4 = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %o4
  store float %s4, ptr addrspace(1) %p4, align 4
  br i1 %c5, label %st5, label %exit
st5:
  %n5 = mul i64 %N64, 5
  %o5 = add i64 %n5, %row64
  %p5 = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %o5
  store float %s5, ptr addrspace(1) %p5, align 4
  br i1 %c6, label %st6, label %exit
st6:
  %n6 = mul i64 %N64, 6
  %o6 = add i64 %n6, %row64
  %p6 = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %o6
  store float %s6, ptr addrspace(1) %p6, align 4
  br i1 %c7, label %st7, label %exit
st7:
  %n7 = mul i64 %N64, 7
  %o7 = add i64 %n7, %row64
  %p7 = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %o7
  store float %s7, ptr addrspace(1) %p7, align 4
  br label %exit

exit:
  ret void
}


; =============================================================================
; Track C6: 32M x 64N RDNA 3.5 INT8 WMMA Q4_K GEMM (reads DFlash2 weights ONCE for S=4..8!)
; Grid: ceil(N/64) * ceil(M/32) * 128, WG=128 (4 waves; each wave = 32M x 16N)
; =============================================================================
define amdgpu_kernel void @gemm_q4k_wmma32_w32(
    ptr addrspace(1) noalias readonly %w_q4k,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias writeonly %y_f32,
    i32 %N,
    i32 %K,
    i32 %M) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %col   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4

  %N_t64 = add i32 %N, 63
  %n_wgx = lshr i32 %N_t64, 6
  %m_tile = udiv i32 %gid, %n_wgx
  %n_wg   = urem i32 %gid, %n_wgx
  %m_base = shl i32 %m_tile, 5
  %n_wg64 = shl i32 %n_wg, 6
  %w16    = shl i32 %wave, 4
  %n_base = add i32 %n_wg64, %w16
  %ok_n   = icmp ult i32 %n_base, %N
  br i1 %ok_n, label %setup, label %exit

setup:
  %nblk    = lshr i32 %K, 8
  %nblk64  = zext i32 %nblk to i64
  %nqb     = lshr i32 %K, 5
  %nqb64   = zext i32 %nqb to i64
  %K64     = zext i32 %K to i64
  %N64     = zext i32 %N to i64
  %row_b   = mul i64 %nblk64, 144

  %Nm1     = sub i32 %N, 1
  %n_raw   = add i32 %n_base, %col
  %n_ok    = icmp ult i32 %n_raw, %N
  %n_clmp  = select i1 %n_ok, i32 %n_raw, i32 %Nm1
  %n_c64   = zext i32 %n_clmp to i64
  %w_off   = mul i64 %n_c64, %row_b
  %w_row   = getelementptr inbounds i8, ptr addrspace(1) %w_q4k, i64 %w_off

  %Mm1     = sub i32 %M, 1
  %m0_raw  = add i32 %m_base, %col
  %m0_ok   = icmp ult i32 %m0_raw, %M
  %m0_clmp = select i1 %m0_ok, i32 %m0_raw, i32 %Mm1
  %m0_c64  = zext i32 %m0_clmp to i64
  %x0_off  = mul i64 %m0_c64, %K64
  %x_row0  = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x0_off

  %m_hi    = add i32 %m_base, 16
  %has_hi  = icmp ult i32 %m_hi, %M
  %m1_raw  = add i32 %m_hi, %col
  %m1_ok   = icmp ult i32 %m1_raw, %M
  %m1_clmp = select i1 %m1_ok, i32 %m1_raw, i32 %Mm1
  %m1_c64  = zext i32 %m1_clmp to i64
  %x1_off  = mul i64 %m1_c64, %K64
  %x_row1  = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x1_off

  %m0_h    = add i32 %m_base, %half
  %m1_h    = add i32 %m_hi, %half
  br label %blk_loop

blk_loop:
  %blk  = phi i32 [ 0, %setup ], [ %blk_n, %blk_done ]
  %f0 = phi float [ 0.0, %setup ], [ %f0_s, %blk_done ]
  %f1 = phi float [ 0.0, %setup ], [ %f1_s, %blk_done ]
  %f2 = phi float [ 0.0, %setup ], [ %f2_s, %blk_done ]
  %f3 = phi float [ 0.0, %setup ], [ %f3_s, %blk_done ]
  %f4 = phi float [ 0.0, %setup ], [ %f4_s, %blk_done ]
  %f5 = phi float [ 0.0, %setup ], [ %f5_s, %blk_done ]
  %f6 = phi float [ 0.0, %setup ], [ %f6_s, %blk_done ]
  %f7 = phi float [ 0.0, %setup ], [ %f7_s, %blk_done ]
  %f8 = phi float [ 0.0, %setup ], [ %f8_s, %blk_done ]
  %f9 = phi float [ 0.0, %setup ], [ %f9_s, %blk_done ]
  %f10 = phi float [ 0.0, %setup ], [ %f10_s, %blk_done ]
  %f11 = phi float [ 0.0, %setup ], [ %f11_s, %blk_done ]
  %f12 = phi float [ 0.0, %setup ], [ %f12_s, %blk_done ]
  %f13 = phi float [ 0.0, %setup ], [ %f13_s, %blk_done ]
  %f14 = phi float [ 0.0, %setup ], [ %f14_s, %blk_done ]
  %f15 = phi float [ 0.0, %setup ], [ %f15_s, %blk_done ]
  %cblk = icmp ult i32 %blk, %nblk
  br i1 %cblk, label %blk_body, label %store_out

blk_body:
  %blk64 = zext i32 %blk to i64
  %boff  = mul i64 %blk64, 144
  %pw    = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  %dh    = load half, ptr addrspace(1) %pw, align 2
  %pdm   = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 2
  %dmh   = load half, ptr addrspace(1) %pdm, align 2
  %df    = fpext half %dh to float
  %dmf   = fpext half %dmh to float
  %ndmf  = fneg float %dmf
  %k_b0  = shl i64 %blk64, 8
  %qb_b0 = shl i64 %blk64, 3
  br label %sb_loop

sb_loop:
  %j = phi i32 [ 0, %blk_body ], [ %j_n, %sb_next ]
  %s0 = phi float [ %f0, %blk_body ], [ %s0_n, %sb_next ]
  %s1 = phi float [ %f1, %blk_body ], [ %s1_n, %sb_next ]
  %s2 = phi float [ %f2, %blk_body ], [ %s2_n, %sb_next ]
  %s3 = phi float [ %f3, %blk_body ], [ %s3_n, %sb_next ]
  %s4 = phi float [ %f4, %blk_body ], [ %s4_n, %sb_next ]
  %s5 = phi float [ %f5, %blk_body ], [ %s5_n, %sb_next ]
  %s6 = phi float [ %f6, %blk_body ], [ %s6_n, %sb_next ]
  %s7 = phi float [ %f7, %blk_body ], [ %s7_n, %sb_next ]
  %s8 = phi float [ %f8, %blk_body ], [ %s8_n, %sb_next ]
  %s9 = phi float [ %f9, %blk_body ], [ %s9_n, %sb_next ]
  %s10 = phi float [ %f10, %blk_body ], [ %s10_n, %sb_next ]
  %s11 = phi float [ %f11, %blk_body ], [ %s11_n, %sb_next ]
  %s12 = phi float [ %f12, %blk_body ], [ %s12_n, %sb_next ]
  %s13 = phi float [ %f13, %blk_body ], [ %s13_n, %sb_next ]
  %s14 = phi float [ %f14, %blk_body ], [ %s14_n, %sb_next ]
  %s15 = phi float [ %f15, %blk_body ], [ %s15_n, %sb_next ]
  %cj = icmp ult i32 %j, 8
  br i1 %cj, label %sb_body, label %blk_done

sb_body:
  %j_lt4 = icmp ult i32 %j, 4
  br i1 %j_lt4, label %sc_lo, label %sc_hi

sc_lo:
  %o_d0 = add i32 %j, 4
  %o_m0 = add i32 %j, 8
  %od0_64 = zext i32 %o_d0 to i64
  %om0_64 = zext i32 %o_m0 to i64
  %pd0  = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 %od0_64
  %pm0  = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 %om0_64
  %bd0  = load i8, ptr addrspace(1) %pd0, align 1
  %bm0  = load i8, ptr addrspace(1) %pm0, align 1
  %zd0  = zext i8 %bd0 to i32
  %zm0  = zext i8 %bm0 to i32
  %scl0 = and i32 %zd0, 63
  %mnl0 = and i32 %zm0, 63
  br label %got_sc

sc_hi:
  %o_h0 = add i32 %j, 8
  %o_h1 = add i32 %j, 0
  %o_h2 = add i32 %j, 4
  %oh0_64 = zext i32 %o_h0 to i64
  %oh1_64 = zext i32 %o_h1 to i64
  %oh2_64 = zext i32 %o_h2 to i64
  %ph0  = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 %oh0_64
  %ph1  = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 %oh1_64
  %ph2  = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 %oh2_64
  %bh0  = load i8, ptr addrspace(1) %ph0, align 1
  %bh1  = load i8, ptr addrspace(1) %ph1, align 1
  %bh2  = load i8, ptr addrspace(1) %ph2, align 1
  %zh0  = zext i8 %bh0 to i32
  %zh1  = zext i8 %bh1 to i32
  %zh2  = zext i8 %bh2 to i32
  %slo  = and i32 %zh0, 15
  %shi0 = lshr i32 %zh1, 6
  %shi1 = shl i32 %shi0, 4
  %sch0 = or i32 %slo, %shi1
  %mlo  = lshr i32 %zh0, 4
  %mhi0 = lshr i32 %zh2, 6
  %mhi1 = shl i32 %mhi0, 4
  %mnh0 = or i32 %mlo, %mhi1
  br label %got_sc

got_sc:
  %sc_i = phi i32 [ %scl0, %sc_lo ], [ %sch0, %sc_hi ]
  %mn_i = phi i32 [ %mnl0, %sc_lo ], [ %mnh0, %sc_hi ]
  %sc_f = uitofp i32 %sc_i to float
  %mn_f = uitofp i32 %mn_i to float
  %d_sc = fmul float %df, %sc_f
  %nm_sc = fmul float %ndmf, %mn_f

  %g    = lshr i32 %j, 1
  %odd  = and i32 %j, 1
  %g32  = shl i32 %g, 5
  %qso  = add i32 %g32, 16
  %qso64 = zext i32 %qso to i64
  %pqs0 = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 %qso64
  %pqs1 = getelementptr inbounds i8, ptr addrspace(1) %pqs0, i64 16
  %qs0  = load <4 x i32>, ptr addrspace(1) %pqs0, align 2
  %qs1  = load <4 x i32>, ptr addrspace(1) %pqs1, align 2

  %sh_b = shl i32 %odd, 2
  %vsh0 = insertelement <4 x i32> poison, i32 %sh_b, i32 0
  %vsh  = shufflevector <4 x i32> %vsh0, <4 x i32> poison, <4 x i32> zeroinitializer
  %qs0s = lshr <4 x i32> %qs0, %vsh
  %qs1s = lshr <4 x i32> %qs1, %vsh
  %wb0  = and <4 x i32> %qs0s, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %wb1  = and <4 x i32> %qs1s, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>

  %j64  = zext i32 %j to i64
  %j32  = shl i64 %j64, 5
  %k_off = add i64 %k_b0, %j32
  %px0a = getelementptr inbounds i8, ptr addrspace(1) %x_row0, i64 %k_off
  %px0b = getelementptr inbounds i8, ptr addrspace(1) %px0a, i64 16
  %xa0a = load <4 x i32>, ptr addrspace(1) %px0a, align 16
  %xa0b = load <4 x i32>, ptr addrspace(1) %px0b, align 16

  %aq0_0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0a, i1 false, <4 x i32> %wb0, <8 x i32> zeroinitializer, i1 false)
  %aq0   = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0b, i1 false, <4 x i32> %wb1, <8 x i32> %aq0_0, i1 false)
  %ao0_0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0a, i1 false, <4 x i32> <i32 16843009, i32 16843009, i32 16843009, i32 16843009>, <8 x i32> zeroinitializer, i1 false)
  %ao0   = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0b, i1 false, <4 x i32> <i32 16843009, i32 16843009, i32 16843009, i32 16843009>, <8 x i32> %ao0_0, i1 false)

  %qb_idx = add i64 %qb_b0, %j64
  %mr0_0 = add i32 %m0_h, 0
  %mv0_0 = icmp ult i32 %mr0_0, %M
  %mc0_0 = select i1 %mv0_0, i32 %mr0_0, i32 %Mm1
  %m64_0_0 = zext i32 %mc0_0 to i64
  %xo0_0 = mul i64 %m64_0_0, %nqb64
  %xi0_0 = add i64 %xo0_0, %qb_idx
  %pxs0_0 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xi0_0
  %xs0_0 = load float, ptr addrspace(1) %pxs0_0, align 4
  %qi0_0 = extractelement <8 x i32> %aq0, i32 0
  %oi0_0 = extractelement <8 x i32> %ao0, i32 0
  %qf0_0 = sitofp i32 %qi0_0 to float
  %of0_0 = sitofp i32 %oi0_0 to float
  %p0_0  = fmul float %d_sc, %qf0_0
  %v0_0  = call float @llvm.fma.f32(float %nm_sc, float %of0_0, float %p0_0)
  %s0_n  = call float @llvm.fma.f32(float %xs0_0, float %v0_0, float %s0)
  %mr0_1 = add i32 %m0_h, 2
  %mv0_1 = icmp ult i32 %mr0_1, %M
  %mc0_1 = select i1 %mv0_1, i32 %mr0_1, i32 %Mm1
  %m64_0_1 = zext i32 %mc0_1 to i64
  %xo0_1 = mul i64 %m64_0_1, %nqb64
  %xi0_1 = add i64 %xo0_1, %qb_idx
  %pxs0_1 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xi0_1
  %xs0_1 = load float, ptr addrspace(1) %pxs0_1, align 4
  %qi0_1 = extractelement <8 x i32> %aq0, i32 1
  %oi0_1 = extractelement <8 x i32> %ao0, i32 1
  %qf0_1 = sitofp i32 %qi0_1 to float
  %of0_1 = sitofp i32 %oi0_1 to float
  %p0_1  = fmul float %d_sc, %qf0_1
  %v0_1  = call float @llvm.fma.f32(float %nm_sc, float %of0_1, float %p0_1)
  %s1_n  = call float @llvm.fma.f32(float %xs0_1, float %v0_1, float %s1)
  %mr0_2 = add i32 %m0_h, 4
  %mv0_2 = icmp ult i32 %mr0_2, %M
  %mc0_2 = select i1 %mv0_2, i32 %mr0_2, i32 %Mm1
  %m64_0_2 = zext i32 %mc0_2 to i64
  %xo0_2 = mul i64 %m64_0_2, %nqb64
  %xi0_2 = add i64 %xo0_2, %qb_idx
  %pxs0_2 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xi0_2
  %xs0_2 = load float, ptr addrspace(1) %pxs0_2, align 4
  %qi0_2 = extractelement <8 x i32> %aq0, i32 2
  %oi0_2 = extractelement <8 x i32> %ao0, i32 2
  %qf0_2 = sitofp i32 %qi0_2 to float
  %of0_2 = sitofp i32 %oi0_2 to float
  %p0_2  = fmul float %d_sc, %qf0_2
  %v0_2  = call float @llvm.fma.f32(float %nm_sc, float %of0_2, float %p0_2)
  %s2_n  = call float @llvm.fma.f32(float %xs0_2, float %v0_2, float %s2)
  %mr0_3 = add i32 %m0_h, 6
  %mv0_3 = icmp ult i32 %mr0_3, %M
  %mc0_3 = select i1 %mv0_3, i32 %mr0_3, i32 %Mm1
  %m64_0_3 = zext i32 %mc0_3 to i64
  %xo0_3 = mul i64 %m64_0_3, %nqb64
  %xi0_3 = add i64 %xo0_3, %qb_idx
  %pxs0_3 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xi0_3
  %xs0_3 = load float, ptr addrspace(1) %pxs0_3, align 4
  %qi0_3 = extractelement <8 x i32> %aq0, i32 3
  %oi0_3 = extractelement <8 x i32> %ao0, i32 3
  %qf0_3 = sitofp i32 %qi0_3 to float
  %of0_3 = sitofp i32 %oi0_3 to float
  %p0_3  = fmul float %d_sc, %qf0_3
  %v0_3  = call float @llvm.fma.f32(float %nm_sc, float %of0_3, float %p0_3)
  %s3_n  = call float @llvm.fma.f32(float %xs0_3, float %v0_3, float %s3)
  %mr0_4 = add i32 %m0_h, 8
  %mv0_4 = icmp ult i32 %mr0_4, %M
  %mc0_4 = select i1 %mv0_4, i32 %mr0_4, i32 %Mm1
  %m64_0_4 = zext i32 %mc0_4 to i64
  %xo0_4 = mul i64 %m64_0_4, %nqb64
  %xi0_4 = add i64 %xo0_4, %qb_idx
  %pxs0_4 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xi0_4
  %xs0_4 = load float, ptr addrspace(1) %pxs0_4, align 4
  %qi0_4 = extractelement <8 x i32> %aq0, i32 4
  %oi0_4 = extractelement <8 x i32> %ao0, i32 4
  %qf0_4 = sitofp i32 %qi0_4 to float
  %of0_4 = sitofp i32 %oi0_4 to float
  %p0_4  = fmul float %d_sc, %qf0_4
  %v0_4  = call float @llvm.fma.f32(float %nm_sc, float %of0_4, float %p0_4)
  %s4_n  = call float @llvm.fma.f32(float %xs0_4, float %v0_4, float %s4)
  %mr0_5 = add i32 %m0_h, 10
  %mv0_5 = icmp ult i32 %mr0_5, %M
  %mc0_5 = select i1 %mv0_5, i32 %mr0_5, i32 %Mm1
  %m64_0_5 = zext i32 %mc0_5 to i64
  %xo0_5 = mul i64 %m64_0_5, %nqb64
  %xi0_5 = add i64 %xo0_5, %qb_idx
  %pxs0_5 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xi0_5
  %xs0_5 = load float, ptr addrspace(1) %pxs0_5, align 4
  %qi0_5 = extractelement <8 x i32> %aq0, i32 5
  %oi0_5 = extractelement <8 x i32> %ao0, i32 5
  %qf0_5 = sitofp i32 %qi0_5 to float
  %of0_5 = sitofp i32 %oi0_5 to float
  %p0_5  = fmul float %d_sc, %qf0_5
  %v0_5  = call float @llvm.fma.f32(float %nm_sc, float %of0_5, float %p0_5)
  %s5_n  = call float @llvm.fma.f32(float %xs0_5, float %v0_5, float %s5)
  %mr0_6 = add i32 %m0_h, 12
  %mv0_6 = icmp ult i32 %mr0_6, %M
  %mc0_6 = select i1 %mv0_6, i32 %mr0_6, i32 %Mm1
  %m64_0_6 = zext i32 %mc0_6 to i64
  %xo0_6 = mul i64 %m64_0_6, %nqb64
  %xi0_6 = add i64 %xo0_6, %qb_idx
  %pxs0_6 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xi0_6
  %xs0_6 = load float, ptr addrspace(1) %pxs0_6, align 4
  %qi0_6 = extractelement <8 x i32> %aq0, i32 6
  %oi0_6 = extractelement <8 x i32> %ao0, i32 6
  %qf0_6 = sitofp i32 %qi0_6 to float
  %of0_6 = sitofp i32 %oi0_6 to float
  %p0_6  = fmul float %d_sc, %qf0_6
  %v0_6  = call float @llvm.fma.f32(float %nm_sc, float %of0_6, float %p0_6)
  %s6_n  = call float @llvm.fma.f32(float %xs0_6, float %v0_6, float %s6)
  %mr0_7 = add i32 %m0_h, 14
  %mv0_7 = icmp ult i32 %mr0_7, %M
  %mc0_7 = select i1 %mv0_7, i32 %mr0_7, i32 %Mm1
  %m64_0_7 = zext i32 %mc0_7 to i64
  %xo0_7 = mul i64 %m64_0_7, %nqb64
  %xi0_7 = add i64 %xo0_7, %qb_idx
  %pxs0_7 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xi0_7
  %xs0_7 = load float, ptr addrspace(1) %pxs0_7, align 4
  %qi0_7 = extractelement <8 x i32> %aq0, i32 7
  %oi0_7 = extractelement <8 x i32> %ao0, i32 7
  %qf0_7 = sitofp i32 %qi0_7 to float
  %of0_7 = sitofp i32 %oi0_7 to float
  %p0_7  = fmul float %d_sc, %qf0_7
  %v0_7  = call float @llvm.fma.f32(float %nm_sc, float %of0_7, float %p0_7)
  %s7_n  = call float @llvm.fma.f32(float %xs0_7, float %v0_7, float %s7)
  br i1 %has_hi, label %sb_hi, label %sb_skip_hi

sb_hi:
  %px1a = getelementptr inbounds i8, ptr addrspace(1) %x_row1, i64 %k_off
  %px1b = getelementptr inbounds i8, ptr addrspace(1) %px1a, i64 16
  %xa1a = load <4 x i32>, ptr addrspace(1) %px1a, align 16
  %xa1b = load <4 x i32>, ptr addrspace(1) %px1b, align 16
  %aq1_0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1a, i1 false, <4 x i32> %wb0, <8 x i32> zeroinitializer, i1 false)
  %aq1   = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1b, i1 false, <4 x i32> %wb1, <8 x i32> %aq1_0, i1 false)
  %ao1_0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1a, i1 false, <4 x i32> <i32 16843009, i32 16843009, i32 16843009, i32 16843009>, <8 x i32> zeroinitializer, i1 false)
  %ao1   = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1b, i1 false, <4 x i32> <i32 16843009, i32 16843009, i32 16843009, i32 16843009>, <8 x i32> %ao1_0, i1 false)
  %mr1_0 = add i32 %m1_h, 0
  %mv1_0 = icmp ult i32 %mr1_0, %M
  %mc1_0 = select i1 %mv1_0, i32 %mr1_0, i32 %Mm1
  %m64_1_0 = zext i32 %mc1_0 to i64
  %xo1_0 = mul i64 %m64_1_0, %nqb64
  %xi1_0 = add i64 %xo1_0, %qb_idx
  %pxs1_0 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xi1_0
  %xs1_0 = load float, ptr addrspace(1) %pxs1_0, align 4
  %qi1_0 = extractelement <8 x i32> %aq1, i32 0
  %oi1_0 = extractelement <8 x i32> %ao1, i32 0
  %qf1_0 = sitofp i32 %qi1_0 to float
  %of1_0 = sitofp i32 %oi1_0 to float
  %p1_0  = fmul float %d_sc, %qf1_0
  %v1_0  = call float @llvm.fma.f32(float %nm_sc, float %of1_0, float %p1_0)
  %s8_hi = call float @llvm.fma.f32(float %xs1_0, float %v1_0, float %s8)
  %mr1_1 = add i32 %m1_h, 2
  %mv1_1 = icmp ult i32 %mr1_1, %M
  %mc1_1 = select i1 %mv1_1, i32 %mr1_1, i32 %Mm1
  %m64_1_1 = zext i32 %mc1_1 to i64
  %xo1_1 = mul i64 %m64_1_1, %nqb64
  %xi1_1 = add i64 %xo1_1, %qb_idx
  %pxs1_1 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xi1_1
  %xs1_1 = load float, ptr addrspace(1) %pxs1_1, align 4
  %qi1_1 = extractelement <8 x i32> %aq1, i32 1
  %oi1_1 = extractelement <8 x i32> %ao1, i32 1
  %qf1_1 = sitofp i32 %qi1_1 to float
  %of1_1 = sitofp i32 %oi1_1 to float
  %p1_1  = fmul float %d_sc, %qf1_1
  %v1_1  = call float @llvm.fma.f32(float %nm_sc, float %of1_1, float %p1_1)
  %s9_hi = call float @llvm.fma.f32(float %xs1_1, float %v1_1, float %s9)
  %mr1_2 = add i32 %m1_h, 4
  %mv1_2 = icmp ult i32 %mr1_2, %M
  %mc1_2 = select i1 %mv1_2, i32 %mr1_2, i32 %Mm1
  %m64_1_2 = zext i32 %mc1_2 to i64
  %xo1_2 = mul i64 %m64_1_2, %nqb64
  %xi1_2 = add i64 %xo1_2, %qb_idx
  %pxs1_2 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xi1_2
  %xs1_2 = load float, ptr addrspace(1) %pxs1_2, align 4
  %qi1_2 = extractelement <8 x i32> %aq1, i32 2
  %oi1_2 = extractelement <8 x i32> %ao1, i32 2
  %qf1_2 = sitofp i32 %qi1_2 to float
  %of1_2 = sitofp i32 %oi1_2 to float
  %p1_2  = fmul float %d_sc, %qf1_2
  %v1_2  = call float @llvm.fma.f32(float %nm_sc, float %of1_2, float %p1_2)
  %s10_hi = call float @llvm.fma.f32(float %xs1_2, float %v1_2, float %s10)
  %mr1_3 = add i32 %m1_h, 6
  %mv1_3 = icmp ult i32 %mr1_3, %M
  %mc1_3 = select i1 %mv1_3, i32 %mr1_3, i32 %Mm1
  %m64_1_3 = zext i32 %mc1_3 to i64
  %xo1_3 = mul i64 %m64_1_3, %nqb64
  %xi1_3 = add i64 %xo1_3, %qb_idx
  %pxs1_3 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xi1_3
  %xs1_3 = load float, ptr addrspace(1) %pxs1_3, align 4
  %qi1_3 = extractelement <8 x i32> %aq1, i32 3
  %oi1_3 = extractelement <8 x i32> %ao1, i32 3
  %qf1_3 = sitofp i32 %qi1_3 to float
  %of1_3 = sitofp i32 %oi1_3 to float
  %p1_3  = fmul float %d_sc, %qf1_3
  %v1_3  = call float @llvm.fma.f32(float %nm_sc, float %of1_3, float %p1_3)
  %s11_hi = call float @llvm.fma.f32(float %xs1_3, float %v1_3, float %s11)
  %mr1_4 = add i32 %m1_h, 8
  %mv1_4 = icmp ult i32 %mr1_4, %M
  %mc1_4 = select i1 %mv1_4, i32 %mr1_4, i32 %Mm1
  %m64_1_4 = zext i32 %mc1_4 to i64
  %xo1_4 = mul i64 %m64_1_4, %nqb64
  %xi1_4 = add i64 %xo1_4, %qb_idx
  %pxs1_4 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xi1_4
  %xs1_4 = load float, ptr addrspace(1) %pxs1_4, align 4
  %qi1_4 = extractelement <8 x i32> %aq1, i32 4
  %oi1_4 = extractelement <8 x i32> %ao1, i32 4
  %qf1_4 = sitofp i32 %qi1_4 to float
  %of1_4 = sitofp i32 %oi1_4 to float
  %p1_4  = fmul float %d_sc, %qf1_4
  %v1_4  = call float @llvm.fma.f32(float %nm_sc, float %of1_4, float %p1_4)
  %s12_hi = call float @llvm.fma.f32(float %xs1_4, float %v1_4, float %s12)
  %mr1_5 = add i32 %m1_h, 10
  %mv1_5 = icmp ult i32 %mr1_5, %M
  %mc1_5 = select i1 %mv1_5, i32 %mr1_5, i32 %Mm1
  %m64_1_5 = zext i32 %mc1_5 to i64
  %xo1_5 = mul i64 %m64_1_5, %nqb64
  %xi1_5 = add i64 %xo1_5, %qb_idx
  %pxs1_5 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xi1_5
  %xs1_5 = load float, ptr addrspace(1) %pxs1_5, align 4
  %qi1_5 = extractelement <8 x i32> %aq1, i32 5
  %oi1_5 = extractelement <8 x i32> %ao1, i32 5
  %qf1_5 = sitofp i32 %qi1_5 to float
  %of1_5 = sitofp i32 %oi1_5 to float
  %p1_5  = fmul float %d_sc, %qf1_5
  %v1_5  = call float @llvm.fma.f32(float %nm_sc, float %of1_5, float %p1_5)
  %s13_hi = call float @llvm.fma.f32(float %xs1_5, float %v1_5, float %s13)
  %mr1_6 = add i32 %m1_h, 12
  %mv1_6 = icmp ult i32 %mr1_6, %M
  %mc1_6 = select i1 %mv1_6, i32 %mr1_6, i32 %Mm1
  %m64_1_6 = zext i32 %mc1_6 to i64
  %xo1_6 = mul i64 %m64_1_6, %nqb64
  %xi1_6 = add i64 %xo1_6, %qb_idx
  %pxs1_6 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xi1_6
  %xs1_6 = load float, ptr addrspace(1) %pxs1_6, align 4
  %qi1_6 = extractelement <8 x i32> %aq1, i32 6
  %oi1_6 = extractelement <8 x i32> %ao1, i32 6
  %qf1_6 = sitofp i32 %qi1_6 to float
  %of1_6 = sitofp i32 %oi1_6 to float
  %p1_6  = fmul float %d_sc, %qf1_6
  %v1_6  = call float @llvm.fma.f32(float %nm_sc, float %of1_6, float %p1_6)
  %s14_hi = call float @llvm.fma.f32(float %xs1_6, float %v1_6, float %s14)
  %mr1_7 = add i32 %m1_h, 14
  %mv1_7 = icmp ult i32 %mr1_7, %M
  %mc1_7 = select i1 %mv1_7, i32 %mr1_7, i32 %Mm1
  %m64_1_7 = zext i32 %mc1_7 to i64
  %xo1_7 = mul i64 %m64_1_7, %nqb64
  %xi1_7 = add i64 %xo1_7, %qb_idx
  %pxs1_7 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xi1_7
  %xs1_7 = load float, ptr addrspace(1) %pxs1_7, align 4
  %qi1_7 = extractelement <8 x i32> %aq1, i32 7
  %oi1_7 = extractelement <8 x i32> %ao1, i32 7
  %qf1_7 = sitofp i32 %qi1_7 to float
  %of1_7 = sitofp i32 %oi1_7 to float
  %p1_7  = fmul float %d_sc, %qf1_7
  %v1_7  = call float @llvm.fma.f32(float %nm_sc, float %of1_7, float %p1_7)
  %s15_hi = call float @llvm.fma.f32(float %xs1_7, float %v1_7, float %s15)
  br label %sb_next

sb_skip_hi:
  br label %sb_next

sb_next:
  %s8_n = phi float [ %s8_hi, %sb_hi ], [ %s8, %sb_skip_hi ]
  %s9_n = phi float [ %s9_hi, %sb_hi ], [ %s9, %sb_skip_hi ]
  %s10_n = phi float [ %s10_hi, %sb_hi ], [ %s10, %sb_skip_hi ]
  %s11_n = phi float [ %s11_hi, %sb_hi ], [ %s11, %sb_skip_hi ]
  %s12_n = phi float [ %s12_hi, %sb_hi ], [ %s12, %sb_skip_hi ]
  %s13_n = phi float [ %s13_hi, %sb_hi ], [ %s13, %sb_skip_hi ]
  %s14_n = phi float [ %s14_hi, %sb_hi ], [ %s14, %sb_skip_hi ]
  %s15_n = phi float [ %s15_hi, %sb_hi ], [ %s15, %sb_skip_hi ]
  %j_n = add i32 %j, 1
  br label %sb_loop

blk_done:
  %f0_s = phi float [ %s0, %sb_loop ]
  %f1_s = phi float [ %s1, %sb_loop ]
  %f2_s = phi float [ %s2, %sb_loop ]
  %f3_s = phi float [ %s3, %sb_loop ]
  %f4_s = phi float [ %s4, %sb_loop ]
  %f5_s = phi float [ %s5, %sb_loop ]
  %f6_s = phi float [ %s6, %sb_loop ]
  %f7_s = phi float [ %s7, %sb_loop ]
  %f8_s = phi float [ %s8, %sb_loop ]
  %f9_s = phi float [ %s9, %sb_loop ]
  %f10_s = phi float [ %s10, %sb_loop ]
  %f11_s = phi float [ %s11, %sb_loop ]
  %f12_s = phi float [ %s12, %sb_loop ]
  %f13_s = phi float [ %s13, %sb_loop ]
  %f14_s = phi float [ %s14, %sb_loop ]
  %f15_s = phi float [ %s15, %sb_loop ]
  %blk_n = add i32 %blk, 1
  br label %blk_loop

store_out:
  br i1 %n_ok, label %do_st0, label %exit
do_st0:
  %sr0_0 = add i32 %m0_h, 0
  %sv0_0 = icmp ult i32 %sr0_0, %M
  br i1 %sv0_0, label %wr0_0, label %do_st1
wr0_0:
  %s64_0_0 = zext i32 %sr0_0 to i64
  %yo0_0 = mul i64 %s64_0_0, %N64
  %yi0_0 = add i64 %yo0_0, %n_c64
  %py0_0 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_0
  store float %f0, ptr addrspace(1) %py0_0, align 4
  br label %do_st1
do_st1:
  %sr0_1 = add i32 %m0_h, 2
  %sv0_1 = icmp ult i32 %sr0_1, %M
  br i1 %sv0_1, label %wr0_1, label %do_st2
wr0_1:
  %s64_0_1 = zext i32 %sr0_1 to i64
  %yo0_1 = mul i64 %s64_0_1, %N64
  %yi0_1 = add i64 %yo0_1, %n_c64
  %py0_1 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_1
  store float %f1, ptr addrspace(1) %py0_1, align 4
  br label %do_st2
do_st2:
  %sr0_2 = add i32 %m0_h, 4
  %sv0_2 = icmp ult i32 %sr0_2, %M
  br i1 %sv0_2, label %wr0_2, label %do_st3
wr0_2:
  %s64_0_2 = zext i32 %sr0_2 to i64
  %yo0_2 = mul i64 %s64_0_2, %N64
  %yi0_2 = add i64 %yo0_2, %n_c64
  %py0_2 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_2
  store float %f2, ptr addrspace(1) %py0_2, align 4
  br label %do_st3
do_st3:
  %sr0_3 = add i32 %m0_h, 6
  %sv0_3 = icmp ult i32 %sr0_3, %M
  br i1 %sv0_3, label %wr0_3, label %do_st4
wr0_3:
  %s64_0_3 = zext i32 %sr0_3 to i64
  %yo0_3 = mul i64 %s64_0_3, %N64
  %yi0_3 = add i64 %yo0_3, %n_c64
  %py0_3 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_3
  store float %f3, ptr addrspace(1) %py0_3, align 4
  br label %do_st4
do_st4:
  %sr0_4 = add i32 %m0_h, 8
  %sv0_4 = icmp ult i32 %sr0_4, %M
  br i1 %sv0_4, label %wr0_4, label %do_st5
wr0_4:
  %s64_0_4 = zext i32 %sr0_4 to i64
  %yo0_4 = mul i64 %s64_0_4, %N64
  %yi0_4 = add i64 %yo0_4, %n_c64
  %py0_4 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_4
  store float %f4, ptr addrspace(1) %py0_4, align 4
  br label %do_st5
do_st5:
  %sr0_5 = add i32 %m0_h, 10
  %sv0_5 = icmp ult i32 %sr0_5, %M
  br i1 %sv0_5, label %wr0_5, label %do_st6
wr0_5:
  %s64_0_5 = zext i32 %sr0_5 to i64
  %yo0_5 = mul i64 %s64_0_5, %N64
  %yi0_5 = add i64 %yo0_5, %n_c64
  %py0_5 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_5
  store float %f5, ptr addrspace(1) %py0_5, align 4
  br label %do_st6
do_st6:
  %sr0_6 = add i32 %m0_h, 12
  %sv0_6 = icmp ult i32 %sr0_6, %M
  br i1 %sv0_6, label %wr0_6, label %do_st7
wr0_6:
  %s64_0_6 = zext i32 %sr0_6 to i64
  %yo0_6 = mul i64 %s64_0_6, %N64
  %yi0_6 = add i64 %yo0_6, %n_c64
  %py0_6 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_6
  store float %f6, ptr addrspace(1) %py0_6, align 4
  br label %do_st7
do_st7:
  %sr0_7 = add i32 %m0_h, 14
  %sv0_7 = icmp ult i32 %sr0_7, %M
  br i1 %sv0_7, label %wr0_7, label %chk_hi
wr0_7:
  %s64_0_7 = zext i32 %sr0_7 to i64
  %yo0_7 = mul i64 %s64_0_7, %N64
  %yi0_7 = add i64 %yo0_7, %n_c64
  %py0_7 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_7
  store float %f7, ptr addrspace(1) %py0_7, align 4
  br label %chk_hi
chk_hi:
  br i1 %has_hi, label %do_st8, label %exit
do_st8:
  %sr1_0 = add i32 %m1_h, 0
  %sv1_0 = icmp ult i32 %sr1_0, %M
  br i1 %sv1_0, label %wr1_0, label %do_st9
wr1_0:
  %s64_1_0 = zext i32 %sr1_0 to i64
  %yo1_0 = mul i64 %s64_1_0, %N64
  %yi1_0 = add i64 %yo1_0, %n_c64
  %py1_0 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_0
  store float %f8, ptr addrspace(1) %py1_0, align 4
  br label %do_st9
do_st9:
  %sr1_1 = add i32 %m1_h, 2
  %sv1_1 = icmp ult i32 %sr1_1, %M
  br i1 %sv1_1, label %wr1_1, label %do_st10
wr1_1:
  %s64_1_1 = zext i32 %sr1_1 to i64
  %yo1_1 = mul i64 %s64_1_1, %N64
  %yi1_1 = add i64 %yo1_1, %n_c64
  %py1_1 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_1
  store float %f9, ptr addrspace(1) %py1_1, align 4
  br label %do_st10
do_st10:
  %sr1_2 = add i32 %m1_h, 4
  %sv1_2 = icmp ult i32 %sr1_2, %M
  br i1 %sv1_2, label %wr1_2, label %do_st11
wr1_2:
  %s64_1_2 = zext i32 %sr1_2 to i64
  %yo1_2 = mul i64 %s64_1_2, %N64
  %yi1_2 = add i64 %yo1_2, %n_c64
  %py1_2 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_2
  store float %f10, ptr addrspace(1) %py1_2, align 4
  br label %do_st11
do_st11:
  %sr1_3 = add i32 %m1_h, 6
  %sv1_3 = icmp ult i32 %sr1_3, %M
  br i1 %sv1_3, label %wr1_3, label %do_st12
wr1_3:
  %s64_1_3 = zext i32 %sr1_3 to i64
  %yo1_3 = mul i64 %s64_1_3, %N64
  %yi1_3 = add i64 %yo1_3, %n_c64
  %py1_3 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_3
  store float %f11, ptr addrspace(1) %py1_3, align 4
  br label %do_st12
do_st12:
  %sr1_4 = add i32 %m1_h, 8
  %sv1_4 = icmp ult i32 %sr1_4, %M
  br i1 %sv1_4, label %wr1_4, label %do_st13
wr1_4:
  %s64_1_4 = zext i32 %sr1_4 to i64
  %yo1_4 = mul i64 %s64_1_4, %N64
  %yi1_4 = add i64 %yo1_4, %n_c64
  %py1_4 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_4
  store float %f12, ptr addrspace(1) %py1_4, align 4
  br label %do_st13
do_st13:
  %sr1_5 = add i32 %m1_h, 10
  %sv1_5 = icmp ult i32 %sr1_5, %M
  br i1 %sv1_5, label %wr1_5, label %do_st14
wr1_5:
  %s64_1_5 = zext i32 %sr1_5 to i64
  %yo1_5 = mul i64 %s64_1_5, %N64
  %yi1_5 = add i64 %yo1_5, %n_c64
  %py1_5 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_5
  store float %f13, ptr addrspace(1) %py1_5, align 4
  br label %do_st14
do_st14:
  %sr1_6 = add i32 %m1_h, 12
  %sv1_6 = icmp ult i32 %sr1_6, %M
  br i1 %sv1_6, label %wr1_6, label %do_st15
wr1_6:
  %s64_1_6 = zext i32 %sr1_6 to i64
  %yo1_6 = mul i64 %s64_1_6, %N64
  %yi1_6 = add i64 %yo1_6, %n_c64
  %py1_6 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_6
  store float %f14, ptr addrspace(1) %py1_6, align 4
  br label %do_st15
do_st15:
  %sr1_7 = add i32 %m1_h, 14
  %sv1_7 = icmp ult i32 %sr1_7, %M
  br i1 %sv1_7, label %wr1_7, label %exit
wr1_7:
  %s64_1_7 = zext i32 %sr1_7 to i64
  %yo1_7 = mul i64 %s64_1_7, %N64
  %yi1_7 = add i64 %yo1_7, %n_c64
  %py1_7 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_7
  store float %f15, ptr addrspace(1) %py1_7, align 4
  br label %exit
exit:
  ret void
}

@qx_a = internal addrspace(3) global [128 x [4 x <8 x half>]] undef, align 16
@qx_b = internal addrspace(3) global [128 x [4 x <8 x half>]] undef, align 16


define internal fastcc <8 x half> @q8xf16_deq8(i32 %w0, i32 %w1, <2 x half> %sc2) alwaysinline {
  %x0  = xor i32 %w0, -2139062144
  %x1  = xor i32 %w1, -2139062144
  %p0  = call i32 @llvm.amdgcn.perm(i32 1677747200, i32 %x0, i32 83952896)
  %p1  = call i32 @llvm.amdgcn.perm(i32 1677747200, i32 %x0, i32 84083970)
  %p2  = call i32 @llvm.amdgcn.perm(i32 1677747200, i32 %x1, i32 83952896)
  %p3  = call i32 @llvm.amdgcn.perm(i32 1677747200, i32 %x1, i32 84083970)
  %h0  = bitcast i32 %p0 to <2 x half>
  %h1  = bitcast i32 %p1 to <2 x half>
  %h2  = bitcast i32 %p2 to <2 x half>
  %h3  = bitcast i32 %p3 to <2 x half>
  %s0  = fadd <2 x half> %h0, <half -1152.0, half -1152.0>
  %s1  = fadd <2 x half> %h1, <half -1152.0, half -1152.0>
  %s2  = fadd <2 x half> %h2, <half -1152.0, half -1152.0>
  %s3  = fadd <2 x half> %h3, <half -1152.0, half -1152.0>
  %m0  = fmul <2 x half> %s0, %sc2
  %m1  = fmul <2 x half> %s1, %sc2
  %m2  = fmul <2 x half> %s2, %sc2
  %m3  = fmul <2 x half> %s3, %sc2
  %q01 = shufflevector <2 x half> %m0, <2 x half> %m1, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %q23 = shufflevector <2 x half> %m2, <2 x half> %m3, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %r8  = shufflevector <4 x half> %q01, <4 x half> %q23, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  ret <8 x half> %r8
}

define internal fastcc <16 x half> @q8xf16_lda(i32 %r, i32 %c0, i32 %c1) alwaysinline {
  %p0 = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_a, i32 0, i32 %r, i32 %c0
  %p1 = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_a, i32 0, i32 %r, i32 %c1
  %h0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %h1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r16 = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r16
}

define internal fastcc <16 x half> @q8xf16_ldb(i32 %r, i32 %c0, i32 %c1) alwaysinline {
  %p0 = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_b, i32 0, i32 %r, i32 %c0
  %p1 = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_b, i32 0, i32 %r, i32 %c1
  %h0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %h1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r16 = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r16
}

define internal fastcc void @q8xf16_st_sub(
    <8 x float> %fv, ptr addrspace(1) %y, i32 %m_sub, i32 %half, i32 %M, i64 %nc64, i64 %LD64, i1 %out_f16) alwaysinline {
entry:
  %r0 = add nuw i32 %m_sub, %half
  br label %lp
lp:
  %i  = phi i32 [0, %entry], [%in, %nx]
  %i2 = shl nuw i32 %i, 1
  %mr = add nuw i32 %r0, %i2
  %ok = icmp ult i32 %mr, %M
  br i1 %ok, label %wr, label %nx
wr:
  %m64 = zext i32 %mr to i64
  %ym  = mul nuw i64 %m64, %LD64
  %yo  = add nuw i64 %ym, %nc64
  %vv  = extractelement <8 x float> %fv, i32 %i
  br i1 %out_f16, label %wh, label %wf
wh:
  %vh  = fptrunc float %vv to half
  %ph  = getelementptr inbounds half, ptr addrspace(1) %y, i64 %yo
  store half %vh, ptr addrspace(1) %ph, align 2
  br label %nx
wf:
  %py  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yo
  store float %vv, ptr addrspace(1) %py, align 4
  br label %nx
nx:
  %in = add nuw i32 %i, 1
  %cc = icmp ult i32 %in, 8
  br i1 %cc, label %lp, label %ret
ret:
  ret void
}

; Grid: ceil(N/128) * ceil(M/128) * 128, WG = 128 (4 waves, 4M x 4N = 32 FP16 WMMAs / K=32!)
define amdgpu_kernel void @gemm_q8_0_xf16_4w_w32(
    ptr addrspace(1) noalias readonly %w_q8,
    ptr addrspace(1) noalias readonly %x_f16,
    ptr addrspace(1) noalias writeonly %y_f32,
    i32 %N, i32 %K, i32 %M, i32 %out_ld) #7 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x() ; 0..127
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5                      ; 0..3
  %lane  = and i32 %tid, 31
  %col   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4

  %Nt128 = add nuw i32 %N, 127
  %n_wgx = lshr i32 %Nt128, 7
  %Mt128 = add nuw i32 %M, 127
  %m_tls = lshr i32 %Mt128, 7
  %gsz   = shl nuw i32 %n_wgx, 3
  %gi    = udiv i32 %gid, %gsz
  %gr    = urem i32 %gid, %gsz
  %mb0   = shl nuw i32 %gi, 3
  %ml    = sub nuw i32 %m_tls, %mb0
  %lt8   = icmp ult i32 %ml, 8
  %mg    = select i1 %lt8, i32 %ml, i32 8
  %n_wg  = udiv i32 %gr, %mg
  %mo    = urem i32 %gr, %mg
  %m_tl  = add nuw i32 %mb0, %mo
  %m_wg  = shl nuw i32 %m_tl, 7
  %n_wg128 = shl nuw i32 %n_wg, 7

  %K64    = zext i32 %K to i64
  %out_f16 = icmp slt i32 %out_ld, 0
  %LD_m   = and i32 %out_ld, 2147483647
  %LD64   = zext i32 %LD_m to i64
  %nblk   = lshr i32 %K, 5
  %nblkm1 = sub nuw i32 %nblk, 1
  %nblk64 = zext i32 %nblk to i64
  %row_b  = mul nuw i64 %nblk64, 34
  %Nm1    = sub nuw i32 %N, 1
  %Mm1    = sub nuw i32 %M, 1

  ; X_f16 cooperative loader: 128T = 32 rows x 4 chunks of 8 halves (4 passes -> 128 rows, 100% coalesced 64B!)
  %lr0    = lshr i32 %tid, 2 ; 0..31
  %lr1    = add nuw i32 %lr0, 32
  %lr2    = add nuw i32 %lr0, 64
  %lr3    = add nuw i32 %lr0, 96
  %lc     = and i32 %tid, 3
  %lr0_s  = lshr i32 %lr0, 1
  %lsw    = and i32 %lr0_s, 3
  %lsc    = xor i32 %lc, %lsw
  %lc8    = shl nuw i32 %lc, 3
  %lc8_64 = zext i32 %lc8 to i64
  %xm_r0 = add nuw i32 %m_wg, %lr0
  %xm_o0 = icmp ult i32 %xm_r0, %M
  %xm_c0 = select i1 %xm_o0, i32 %xm_r0, i32 %Mm1
  %xm_60 = zext i32 %xm_c0 to i64
  %xo_a0 = mul nuw i64 %xm_60, %K64
  %xo_0  = add nuw i64 %xo_a0, %lc8_64
  %px_0  = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo_0
  %xm_r1 = add nuw i32 %m_wg, %lr1
  %xm_o1 = icmp ult i32 %xm_r1, %M
  %xm_c1 = select i1 %xm_o1, i32 %xm_r1, i32 %Mm1
  %xm_61 = zext i32 %xm_c1 to i64
  %xo_a1 = mul nuw i64 %xm_61, %K64
  %xo_1  = add nuw i64 %xo_a1, %lc8_64
  %px_1  = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo_1
  %xm_r2 = add nuw i32 %m_wg, %lr2
  %xm_o2 = icmp ult i32 %xm_r2, %M
  %xm_c2 = select i1 %xm_o2, i32 %xm_r2, i32 %Mm1
  %xm_62 = zext i32 %xm_c2 to i64
  %xo_a2 = mul nuw i64 %xm_62, %K64
  %xo_2  = add nuw i64 %xo_a2, %lc8_64
  %px_2  = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo_2
  %xm_r3 = add nuw i32 %m_wg, %lr3
  %xm_o3 = icmp ult i32 %xm_r3, %M
  %xm_c3 = select i1 %xm_o3, i32 %xm_r3, i32 %Mm1
  %xm_63 = zext i32 %xm_c3 to i64
  %xo_a3 = mul nuw i64 %xm_63, %K64
  %xo_3  = add nuw i64 %xo_a3, %lc8_64
  %px_3  = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo_3

  ; W_q8 cooperative loader: 128T = 1 row per thread (34B -> 32 halves XOR-swizzled into @qx_b!)
  %wr_raw = add nuw i32 %n_wg128, %tid
  %wr_ok  = icmp ult i32 %wr_raw, %N
  %wr_cl  = select i1 %wr_ok, i32 %wr_raw, i32 %Nm1
  %wr_64  = zext i32 %wr_cl to i64
  %w_off  = mul nuw i64 %wr_64, %row_b
  %pw_row = getelementptr inbounds i8, ptr addrspace(1) %w_q8, i64 %w_off
  %tid_s  = lshr i32 %tid, 1
  %w_sw   = and i32 %tid_s, 3
  %ws0    = xor i32 0, %w_sw
  %ws1    = xor i32 1, %w_sw
  %ws2    = xor i32 2, %w_sw
  %ws3    = xor i32 3, %w_sw

  ; Wave tile mapping: 2 M-waves (64M each = 4M tiles) x 2 N-waves (64N each = 4N tiles) -> 16 accumulators!
  %mw     = lshr i32 %wave, 1
  %nw     = and i32 %wave, 1
  %mw64   = shl nuw i32 %mw, 6
  %nw64   = shl nuw i32 %nw, 6
  %ar0    = add nuw i32 %mw64, %col
  %ar1    = add nuw i32 %ar0, 16
  %ar2    = add nuw i32 %ar0, 32
  %ar3    = add nuw i32 %ar0, 48
  %br0    = add nuw i32 %nw64, %col
  %br1    = add nuw i32 %br0, 16
  %br2    = add nuw i32 %br0, 32
  %br3    = add nuw i32 %br0, 48
  %col_s  = lshr i32 %col, 1
  %c_sw   = and i32 %col_s, 3
  %rc0    = xor i32 0, %c_sw
  %rc1    = xor i32 1, %c_sw
  %rc2    = xor i32 2, %c_sw
  %rc3    = xor i32 3, %c_sw

  ; Prologue: load blk=0 into buf=0
  %px0_0  = load <8 x half>, ptr addrspace(1) %px_0, align 16
  %px1_0  = load <8 x half>, ptr addrspace(1) %px_1, align 16
  %px2_0  = load <8 x half>, ptr addrspace(1) %px_2, align 16
  %px3_0  = load <8 x half>, ptr addrspace(1) %px_3, align 16
  %pdh_0  = load half, ptr addrspace(1) %pw_row, align 2
  %pw_d0  = getelementptr inbounds i8, ptr addrspace(1) %pw_row, i64 2
  %pw_d1  = getelementptr inbounds i8, ptr addrspace(1) %pw_row, i64 18
  %pw0_0  = load <4 x i32>, ptr addrspace(1) %pw_d0, align 2
  %pw1_0  = load <4 x i32>, ptr addrspace(1) %pw_d1, align 2

  %la0_0  = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_a, i32 0, i32 %lr0, i32 %lsc
  %la1_0  = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_a, i32 0, i32 %lr1, i32 %lsc
  %la2_0  = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_a, i32 0, i32 %lr2, i32 %lsc
  %la3_0  = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_a, i32 0, i32 %lr3, i32 %lsc
  store <8 x half> %px0_0, ptr addrspace(3) %la0_0, align 16
  store <8 x half> %px1_0, ptr addrspace(3) %la1_0, align 16
  store <8 x half> %px2_0, ptr addrspace(3) %la2_0, align 16
  store <8 x half> %px3_0, ptr addrspace(3) %la3_0, align 16

  %ps0    = insertelement <2 x half> undef, half %pdh_0, i32 0
  %psc2   = shufflevector <2 x half> %ps0, <2 x half> undef, <2 x i32> zeroinitializer
  %pe0    = extractelement <4 x i32> %pw0_0, i32 0
  %pe1    = extractelement <4 x i32> %pw0_0, i32 1
  %pe2    = extractelement <4 x i32> %pw0_0, i32 2
  %pe3    = extractelement <4 x i32> %pw0_0, i32 3
  %pe4    = extractelement <4 x i32> %pw1_0, i32 0
  %pe5    = extractelement <4 x i32> %pw1_0, i32 1
  %pe6    = extractelement <4 x i32> %pw1_0, i32 2
  %pe7    = extractelement <4 x i32> %pw1_0, i32 3
  %pbh0   = call fastcc <8 x half> @q8xf16_deq8(i32 %pe0, i32 %pe1, <2 x half> %psc2)
  %pbh1   = call fastcc <8 x half> @q8xf16_deq8(i32 %pe2, i32 %pe3, <2 x half> %psc2)
  %pbh2   = call fastcc <8 x half> @q8xf16_deq8(i32 %pe4, i32 %pe5, <2 x half> %psc2)
  %pbh3   = call fastcc <8 x half> @q8xf16_deq8(i32 %pe6, i32 %pe7, <2 x half> %psc2)
  %lb0_0  = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_b, i32 0, i32 %tid, i32 %ws0
  %lb1_0  = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_b, i32 0, i32 %tid, i32 %ws1
  %lb2_0  = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_b, i32 0, i32 %tid, i32 %ws2
  %lb3_0  = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @qx_b, i32 0, i32 %tid, i32 %ws3
  store <8 x half> %pbh0, ptr addrspace(3) %lb0_0, align 16
  store <8 x half> %pbh1, ptr addrspace(3) %lb1_0, align 16
  store <8 x half> %pbh2, ptr addrspace(3) %lb2_0, align 16
  store <8 x half> %pbh3, ptr addrspace(3) %lb3_0, align 16
  call fastcc void @wg_barrier_gemv()
  br label %kloop

kloop:
  %b = phi i32 [ 0, %entry ], [ %bn, %st_nx ]
  %c00 = phi <8 x float> [ zeroinitializer, %entry ], [ %c00_n, %st_nx ]
  %c01 = phi <8 x float> [ zeroinitializer, %entry ], [ %c01_n, %st_nx ]
  %c02 = phi <8 x float> [ zeroinitializer, %entry ], [ %c02_n, %st_nx ]
  %c03 = phi <8 x float> [ zeroinitializer, %entry ], [ %c03_n, %st_nx ]
  %c10 = phi <8 x float> [ zeroinitializer, %entry ], [ %c10_n, %st_nx ]
  %c11 = phi <8 x float> [ zeroinitializer, %entry ], [ %c11_n, %st_nx ]
  %c12 = phi <8 x float> [ zeroinitializer, %entry ], [ %c12_n, %st_nx ]
  %c13 = phi <8 x float> [ zeroinitializer, %entry ], [ %c13_n, %st_nx ]
  %c20 = phi <8 x float> [ zeroinitializer, %entry ], [ %c20_n, %st_nx ]
  %c21 = phi <8 x float> [ zeroinitializer, %entry ], [ %c21_n, %st_nx ]
  %c22 = phi <8 x float> [ zeroinitializer, %entry ], [ %c22_n, %st_nx ]
  %c23 = phi <8 x float> [ zeroinitializer, %entry ], [ %c23_n, %st_nx ]
  %c30 = phi <8 x float> [ zeroinitializer, %entry ], [ %c30_n, %st_nx ]
  %c31 = phi <8 x float> [ zeroinitializer, %entry ], [ %c31_n, %st_nx ]
  %c32 = phi <8 x float> [ zeroinitializer, %entry ], [ %c32_n, %st_nx ]
  %c33 = phi <8 x float> [ zeroinitializer, %entry ], [ %c33_n, %st_nx ]
  %bn     = add nuw i32 %b, 1
  %has_nx = icmp ult i32 %b, %nblkm1
  br i1 %has_nx, label %k_pf, label %k_wmma

k_pf:
  %bn64   = zext i32 %bn to i64
  %xko    = shl nuw i64 %bn64, 5
  %wbo    = mul nuw i64 %bn64, 34
  ; Prefetch blk+1 X & W BEFORE the 32 FP16 WMMAs (100% DRAM/WMMA overlap — cannot be sunk past k_wmma!)
  %pxn_0 = getelementptr inbounds half, ptr addrspace(1) %px_0, i64 %xko
  %gx_0p = load <8 x half>, ptr addrspace(1) %pxn_0, align 16
  %pxn_1 = getelementptr inbounds half, ptr addrspace(1) %px_1, i64 %xko
  %gx_1p = load <8 x half>, ptr addrspace(1) %pxn_1, align 16
  %pxn_2 = getelementptr inbounds half, ptr addrspace(1) %px_2, i64 %xko
  %gx_2p = load <8 x half>, ptr addrspace(1) %pxn_2, align 16
  %pxn_3 = getelementptr inbounds half, ptr addrspace(1) %px_3, i64 %xko
  %gx_3p = load <8 x half>, ptr addrspace(1) %pxn_3, align 16
  %pwn    = getelementptr inbounds i8, ptr addrspace(1) %pw_row, i64 %wbo
  %gdh_p  = load half, ptr addrspace(1) %pwn, align 2
  %pwn0   = getelementptr inbounds i8, ptr addrspace(1) %pwn, i64 2
  %pwn1   = getelementptr inbounds i8, ptr addrspace(1) %pwn, i64 18
  %gw0_p  = load <4 x i32>, ptr addrspace(1) %pwn0, align 2
  %gw1_p  = load <4 x i32>, ptr addrspace(1) %pwn1, align 2
  br label %k_wmma

k_wmma:
  %gx_0   = phi <8 x half> [ undef, %kloop ], [ %gx_0p, %k_pf ]
  %gx_1   = phi <8 x half> [ undef, %kloop ], [ %gx_1p, %k_pf ]
  %gx_2   = phi <8 x half> [ undef, %kloop ], [ %gx_2p, %k_pf ]
  %gx_3   = phi <8 x half> [ undef, %kloop ], [ %gx_3p, %k_pf ]
  %gdh    = phi half       [ undef, %kloop ], [ %gdh_p, %k_pf ]
  %gw0    = phi <4 x i32>  [ undef, %kloop ], [ %gw0_p, %k_pf ]
  %gw1    = phi <4 x i32>  [ undef, %kloop ], [ %gw1_p, %k_pf ]
  call void @llvm.amdgcn.sched.barrier(i32 0)

  ; K-slice 0 (k=0..15): 16 FP16 WMMAs with ping-pong A LDS prefetch (0 spills, 0 A-load stalls!)
  %b0_0 = call fastcc <16 x half> @q8xf16_ldb(i32 %br0, i32 %rc0, i32 %rc1)
  %b0_1 = call fastcc <16 x half> @q8xf16_ldb(i32 %br1, i32 %rc0, i32 %rc1)
  %b0_2 = call fastcc <16 x half> @q8xf16_ldb(i32 %br2, i32 %rc0, i32 %rc1)
  %b0_3 = call fastcc <16 x half> @q8xf16_ldb(i32 %br3, i32 %rc0, i32 %rc1)
  %a0_0 = call fastcc <16 x half> @q8xf16_lda(i32 %ar0, i32 %rc0, i32 %rc1)
  %a0_1 = call fastcc <16 x half> @q8xf16_lda(i32 %ar1, i32 %rc0, i32 %rc1)
  %t00 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0_0, <16 x half> %b0_0, <8 x float> %c00)
  %t01 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0_0, <16 x half> %b0_1, <8 x float> %c01)
  %t02 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0_0, <16 x half> %b0_2, <8 x float> %c02)
  %t03 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0_0, <16 x half> %b0_3, <8 x float> %c03)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %a0_2 = call fastcc <16 x half> @q8xf16_lda(i32 %ar2, i32 %rc0, i32 %rc1)
  %t10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0_1, <16 x half> %b0_0, <8 x float> %c10)
  %t11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0_1, <16 x half> %b0_1, <8 x float> %c11)
  %t12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0_1, <16 x half> %b0_2, <8 x float> %c12)
  %t13 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0_1, <16 x half> %b0_3, <8 x float> %c13)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %a0_3 = call fastcc <16 x half> @q8xf16_lda(i32 %ar3, i32 %rc0, i32 %rc1)
  %t20 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0_2, <16 x half> %b0_0, <8 x float> %c20)
  %t21 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0_2, <16 x half> %b0_1, <8 x float> %c21)
  %t22 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0_2, <16 x half> %b0_2, <8 x float> %c22)
  %t23 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0_2, <16 x half> %b0_3, <8 x float> %c23)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %t30 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0_3, <16 x half> %b0_0, <8 x float> %c30)
  %t31 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0_3, <16 x half> %b0_1, <8 x float> %c31)
  %t32 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0_3, <16 x half> %b0_2, <8 x float> %c32)
  %t33 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a0_3, <16 x half> %b0_3, <8 x float> %c33)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  ; K-slice 1 (k=16..31): 16 FP16 WMMAs with ping-pong A LDS prefetch
  %b1_0 = call fastcc <16 x half> @q8xf16_ldb(i32 %br0, i32 %rc2, i32 %rc3)
  %b1_1 = call fastcc <16 x half> @q8xf16_ldb(i32 %br1, i32 %rc2, i32 %rc3)
  %b1_2 = call fastcc <16 x half> @q8xf16_ldb(i32 %br2, i32 %rc2, i32 %rc3)
  %b1_3 = call fastcc <16 x half> @q8xf16_ldb(i32 %br3, i32 %rc2, i32 %rc3)
  %a1_0 = call fastcc <16 x half> @q8xf16_lda(i32 %ar0, i32 %rc2, i32 %rc3)
  %a1_1 = call fastcc <16 x half> @q8xf16_lda(i32 %ar1, i32 %rc2, i32 %rc3)
  %c00_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1_0, <16 x half> %b1_0, <8 x float> %t00)
  %c01_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1_0, <16 x half> %b1_1, <8 x float> %t01)
  %c02_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1_0, <16 x half> %b1_2, <8 x float> %t02)
  %c03_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1_0, <16 x half> %b1_3, <8 x float> %t03)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %a1_2 = call fastcc <16 x half> @q8xf16_lda(i32 %ar2, i32 %rc2, i32 %rc3)
  %c10_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1_1, <16 x half> %b1_0, <8 x float> %t10)
  %c11_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1_1, <16 x half> %b1_1, <8 x float> %t11)
  %c12_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1_1, <16 x half> %b1_2, <8 x float> %t12)
  %c13_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1_1, <16 x half> %b1_3, <8 x float> %t13)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %a1_3 = call fastcc <16 x half> @q8xf16_lda(i32 %ar3, i32 %rc2, i32 %rc3)
  %c20_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1_2, <16 x half> %b1_0, <8 x float> %t20)
  %c21_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1_2, <16 x half> %b1_1, <8 x float> %t21)
  %c22_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1_2, <16 x half> %b1_2, <8 x float> %t22)
  %c23_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1_2, <16 x half> %b1_3, <8 x float> %t23)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %c30_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1_3, <16 x half> %b1_0, <8 x float> %t30)
  %c31_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1_3, <16 x half> %b1_1, <8 x float> %t31)
  %c32_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1_3, <16 x half> %b1_2, <8 x float> %t32)
  %c33_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a1_3, <16 x half> %b1_3, <8 x float> %t33)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br i1 %has_nx, label %st_nx, label %epilogue

st_nx:
  ; Dequant prefetched W_q8 in parallel -> bar #1 (finish LDS reads) -> store single-buf 16 KB LDS -> bar #2!
  %gs0  = insertelement <2 x half> undef, half %gdh, i32 0
  %gsc2 = shufflevector <2 x half> %gs0, <2 x half> undef, <2 x i32> zeroinitializer
  %ge0  = extractelement <4 x i32> %gw0, i32 0
  %ge1  = extractelement <4 x i32> %gw0, i32 1
  %ge2  = extractelement <4 x i32> %gw0, i32 2
  %ge3  = extractelement <4 x i32> %gw0, i32 3
  %ge4  = extractelement <4 x i32> %gw1, i32 0
  %ge5  = extractelement <4 x i32> %gw1, i32 1
  %ge6  = extractelement <4 x i32> %gw1, i32 2
  %ge7  = extractelement <4 x i32> %gw1, i32 3
  %gbh0 = call fastcc <8 x half> @q8xf16_deq8(i32 %ge0, i32 %ge1, <2 x half> %gsc2)
  %gbh1 = call fastcc <8 x half> @q8xf16_deq8(i32 %ge2, i32 %ge3, <2 x half> %gsc2)
  %gbh2 = call fastcc <8 x half> @q8xf16_deq8(i32 %ge4, i32 %ge5, <2 x half> %gsc2)
  %gbh3 = call fastcc <8 x half> @q8xf16_deq8(i32 %ge6, i32 %ge7, <2 x half> %gsc2)
  call fastcc void @wg_barrier_gemv()
  store <8 x half> %gx_0, ptr addrspace(3) %la0_0, align 16
  store <8 x half> %gx_1, ptr addrspace(3) %la1_0, align 16
  store <8 x half> %gx_2, ptr addrspace(3) %la2_0, align 16
  store <8 x half> %gx_3, ptr addrspace(3) %la3_0, align 16
  store <8 x half> %gbh0, ptr addrspace(3) %lb0_0, align 16
  store <8 x half> %gbh1, ptr addrspace(3) %lb1_0, align 16
  store <8 x half> %gbh2, ptr addrspace(3) %lb2_0, align 16
  store <8 x half> %gbh3, ptr addrspace(3) %lb3_0, align 16
  call fastcc void @wg_barrier_gemv()
  br label %kloop

epilogue:
  call fastcc void @wg_barrier_gemv()
  %mg0  = add nuw i32 %m_wg, %mw64
  %elds = getelementptr inbounds [128 x <8 x float>], ptr addrspace(3) @qx_b, i32 0, i32 %tid
  %t8   = shl nuw i32 %tid, 3
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br label %ep_c
ep_c:
  %ec   = phi i32 [ 0, %epilogue ], [ %ec_n, %ep_cn ]
  %ec1  = icmp eq i32 %ec, 1
  %ev1  = select i1 %ec1, <8 x float> %c10_n, <8 x float> %c00_n
  %ec2  = icmp eq i32 %ec, 2
  %ev2  = select i1 %ec2, <8 x float> %c20_n, <8 x float> %ev1
  %ec3  = icmp eq i32 %ec, 3
  %ev3  = select i1 %ec3, <8 x float> %c30_n, <8 x float> %ev2
  %ec4  = icmp eq i32 %ec, 4
  %ev4  = select i1 %ec4, <8 x float> %c01_n, <8 x float> %ev3
  %ec5  = icmp eq i32 %ec, 5
  %ev5  = select i1 %ec5, <8 x float> %c11_n, <8 x float> %ev4
  %ec6  = icmp eq i32 %ec, 6
  %ev6  = select i1 %ec6, <8 x float> %c21_n, <8 x float> %ev5
  %ec7  = icmp eq i32 %ec, 7
  %ev7  = select i1 %ec7, <8 x float> %c31_n, <8 x float> %ev6
  %ec8  = icmp eq i32 %ec, 8
  %ev8  = select i1 %ec8, <8 x float> %c02_n, <8 x float> %ev7
  %ec9  = icmp eq i32 %ec, 9
  %ev9  = select i1 %ec9, <8 x float> %c12_n, <8 x float> %ev8
  %ec10 = icmp eq i32 %ec, 10
  %ev10 = select i1 %ec10, <8 x float> %c22_n, <8 x float> %ev9
  %ec11 = icmp eq i32 %ec, 11
  %ev11 = select i1 %ec11, <8 x float> %c32_n, <8 x float> %ev10
  %ec12 = icmp eq i32 %ec, 12
  %ev12 = select i1 %ec12, <8 x float> %c03_n, <8 x float> %ev11
  %ec13 = icmp eq i32 %ec, 13
  %ev13 = select i1 %ec13, <8 x float> %c13_n, <8 x float> %ev12
  %ec14 = icmp eq i32 %ec, 14
  %ev14 = select i1 %ec14, <8 x float> %c23_n, <8 x float> %ev13
  %ec15 = icmp eq i32 %ec, 15
  %ov8  = select i1 %ec15, <8 x float> %c33_n, <8 x float> %ev14
  %ni  = lshr i32 %ec, 2
  %mi  = and i32 %ec, 3
  %n16 = shl nuw i32 %ni, 4
  %brc = add nuw i32 %br0, %n16
  %ngc = add nuw i32 %n_wg128, %brc
  %okn = icmp ult i32 %ngc, %N
  br i1 %okn, label %ep_st, label %ep_cn
ep_st:
  store <8 x float> %ov8, ptr addrspace(3) %elds, align 16
  %m16 = shl nuw i32 %mi, 4
  %mgc = add nuw i32 %mg0, %m16
  %r0c = add nuw i32 %mgc, %half
  %ng6 = zext i32 %ngc to i64
  br label %ep_i
ep_i:
  %ei  = phi i32 [ 0, %ep_st ], [ %ei_n, %ep_in ]
  %i2  = shl nuw i32 %ei, 1
  %mr  = add nuw i32 %r0c, %i2
  %okm = icmp ult i32 %mr, %M
  br i1 %okm, label %ep_wr, label %ep_in
ep_wr:
  %li  = add nuw i32 %t8, %ei
  %pe  = getelementptr inbounds [1024 x float], ptr addrspace(3) @qx_b, i32 0, i32 %li
  %vv  = load float, ptr addrspace(3) %pe, align 4
  %m64 = zext i32 %mr to i64
  %ym  = mul nuw i64 %m64, %LD64
  %yo  = add nuw i64 %ym, %ng6
  br i1 %out_f16, label %ep_wh, label %ep_wf
ep_wh:
  %vh  = fptrunc float %vv to half
  %ph  = getelementptr inbounds half, ptr addrspace(1) %y_f32, i64 %yo
  store half %vh, ptr addrspace(1) %ph, align 2
  br label %ep_in
ep_wf:
  %py  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo
  store float %vv, ptr addrspace(1) %py, align 4
  br label %ep_in
ep_in:
  %ei_n = add nuw i32 %ei, 1
  %cei  = icmp ult i32 %ei_n, 8
  br i1 %cei, label %ep_i, label %ep_cn, !llvm.loop !0
ep_cn:
  %ec_n = add nuw i32 %ec, 1
  %cec  = icmp ult i32 %ec_n, 16
  br i1 %cec, label %ep_c, label %exit, !llvm.loop !0
exit:
  ret void
}

declare <4 x float> @llvm.fabs.v4f32(<4 x float>) #2
declare <4 x float> @llvm.rint.v4f32(<4 x float>) #2
declare <4 x float> @llvm.maxnum.v4f32(<4 x float>, <4 x float>) #2
declare <4 x float> @llvm.minnum.v4f32(<4 x float>, <4 x float>) #2
declare float @llvm.amdgcn.rcp.f32(float) #2
declare float @llvm.exp2.f32(float) #2
declare void @llvm.amdgcn.s.barrier()
declare void @llvm.amdgcn.sched.barrier(i32) #5
declare i32 @llvm.amdgcn.workitem.id.x() #2
declare i32 @llvm.amdgcn.workgroup.id.x() #2
declare i32 @llvm.amdgcn.ds.swizzle(i32, i32) #2
declare i32 @llvm.amdgcn.permlanex16(i32, i32, i32, i32, i1, i1) #2
declare float @llvm.fma.f32(float, float, float) #2
declare <8 x float> @llvm.fma.v8f32(<8 x float>, <8 x float>, <8 x float>) #2
declare float @llvm.fabs.f32(float) #2
declare float @llvm.maxnum.f32(float, float) #2
declare float @llvm.minnum.f32(float, float) #2
declare float @llvm.rint.f32(float) #2
declare float @llvm.amdgcn.fdot2(<2 x half>, <2 x half>, float, i1) #2
declare i32 @llvm.amdgcn.sudot4(i1, i32, i1, i32, i32, i1) #2
declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1, <4 x i32>, i1, <4 x i32>, <8 x i32>, i1) #2
declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16(<16 x i16>, <16 x i16>, <8 x float>) #2
declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half>, <16 x half>, <8 x float>) #2

attributes #0 = { "amdgpu-flat-work-group-size"="128,128" "amdgpu-waves-per-eu"="4,16" }
attributes #1 = { "amdgpu-flat-work-group-size"="32,32" "amdgpu-waves-per-eu"="4,16" }
attributes #2 = { nounwind readnone speculatable willreturn }
attributes #3 = { "amdgpu-flat-work-group-size"="128,128" "amdgpu-waves-per-eu"="8,16" }
attributes #4 = { "amdgpu-flat-work-group-size"="256,256" "amdgpu-waves-per-eu"="4,16" }
attributes #5 = { convergent nounwind }
attributes #6 = { "amdgpu-flat-work-group-size"="128,128" "amdgpu-waves-per-eu"="3,16" }
attributes #7 = { "amdgpu-flat-work-group-size"="128,128" }
!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.unroll.disable"}
