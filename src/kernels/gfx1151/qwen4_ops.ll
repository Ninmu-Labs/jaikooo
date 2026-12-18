; jaikooo Phase 1B — Complete Wave32 gfx1151 (RDNA 3.5) Operator Suite for Qwen4-35B-A3B
;
; Designed for ZERO-CPU-WAKE AQL ring chaining across all 40 layers of Qwen4-35B-A3B:
;   1.  gemv_f32_w32          — F32 GEMV (MoE router 2048x256, etc.)
;   2.  gemv_bf16_w32         — BF16 GEMV (PLE key/value, QSA indexer)
;   3.  gemv_i4r128_exps_w32  — Batched Top-8 MoE I4R128 GEMV (all 8 experts in 1 dispatch!)
;   4.  fwht128_batched_w32   — Batched Wave32 register-only FWHT-128 (mode=0 pre-su, mode=1 post-sv)
;   5.  hc_rmsnorm_w32        — 4-stream grouped RMSNorm [4, 2048]
;   6.  hc_silu_scale_w32     — Scale by 1/4 + SiLU on lo[0..255], scale by 1/4 on inject[256..259]
;   7.  hc_mix_w32            — mixed[i] = 0.25 * sum_s(xn[s,i] * sigmoid(gate[s,i]))
;   8.  hc_combine_w32        — res[s,i] += (2 * sigmoid(inject[s])) * cur[i]
;   9.  gdn_conv_silu_w32     — Shift conv1d(k=4) state [3, 8192] + depthwise conv + SiLU
;   10. gdn_delta_step_w32    — 32-head Gated DeltaNet recurrent step (L2-norm Q/K + 128x128 state update + out)
;   11. gdn_norm_gate_w32     — Per-head RMSNorm(128) * sigmoid(z) for 32 GDN heads
;   12. qsa_qk_norm_rope_w32  — Split interleaved Q/gate, RMSNorm Q/K, partial NeoX RoPE (rot=64), store KV cache
;   13. qsa_gqa_attn_w32      — 16Q/2KV GQA attention (head_dim=256) + sigmoid(gate)
;   14. moe_topk8_route_w32   — 1-Wave32 softmax(256) + top-8 selection + renormalization -> exp_ids[8], exp_w[8]
;   15. moe_swiglu_8_w32      — SwiGLU(gate, up) across all 8 experts (8 x 512 = 4096)
;   16. moe_reduce_shexp_w32  — Weighted sum of 8 experts + sigmoid(sh_gate) * shexp
;   17. vec_swiglu_w32        — Shared expert SwiGLU (512)
;   18. ple_apply_w32         — blk.1 PLE gate + dilated causal conv1d(k=4, d=3) + residual add

target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

; ---------- Wave32 Register Butterfly Helpers (ZERO LDS!) ----------
define internal float @w32_xor(float %v, i32 %pat) alwaysinline {
  %iv = bitcast float %v to i32
  %sv = call i32 @llvm.amdgcn.ds.swizzle(i32 %iv, i32 %pat)
  %fv = bitcast i32 %sv to float
  ret float %fv
}

define internal float @w32_xor16(float %v) alwaysinline {
  %iv = bitcast float %v to i32
  %sv = call i32 @llvm.amdgcn.permlanex16(i32 %iv, i32 %iv, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %fv = bitcast i32 %sv to float
  ret float %fv
}

define internal float @w32_sum(float %v) alwaysinline {
  %a1 = call float @w32_xor(float %v, i32 1055)
  %v1 = fadd float %v, %a1
  %a2 = call float @w32_xor(float %v1, i32 2079)
  %v2 = fadd float %v1, %a2
  %a4 = call float @w32_xor(float %v2, i32 4127)
  %v4 = fadd float %v2, %a4
  %a8 = call float @w32_xor(float %v4, i32 8223)
  %v8 = fadd float %v4, %a8
  %a16 = call float @w32_xor16(float %v8)
  %v16 = fadd float %v8, %a16
  ret float %v16
}

define internal float @w32_max(float %v) alwaysinline {
  %a1 = call float @w32_xor(float %v, i32 1055)
  %v1 = call float @llvm.maxnum.f32(float %v, float %a1)
  %a2 = call float @w32_xor(float %v1, i32 2079)
  %v2 = call float @llvm.maxnum.f32(float %v1, float %a2)
  %a4 = call float @w32_xor(float %v2, i32 4127)
  %v4 = call float @llvm.maxnum.f32(float %v2, float %a4)
  %a8 = call float @w32_xor(float %v4, i32 8223)
  %v8 = call float @llvm.maxnum.f32(float %v4, float %a8)
  %a16 = call float @w32_xor16(float %v8)
  %v16 = call float @llvm.maxnum.f32(float %v8, float %a16)
  ret float %v16
}

define internal float @fast_exp(float %x) alwaysinline {
  %x2 = fmul float %x, 0x3FF7154760000000 ; log2(e) = 1.4426950408889634
  %r  = call float @llvm.exp2.f32(float %x2)
  ret float %r
}

define internal float @fast_log(float %x) alwaysinline {
  %l2 = call float asm "v_log_f32_e32 $0, $1", "=v,v"(float %x)
  %r  = fmul float %l2, 0x3FE62E4300000000 ; ln(2) = 0.6931471805599453
  ret float %r
}

define internal float @sigmoid_f32(float %x) alwaysinline {
  %nx = fneg float %x
  %e  = call float @fast_exp(float %nx)
  %d  = fadd float 1.0, %e
  %r  = call float @llvm.amdgcn.rcp.f32(float %d)
  ret float %r
}

define internal float @silu_f32(float %x) alwaysinline {
  %s = call float @sigmoid_f32(float %x)
  %r = fmul float %x, %s
  ret float %r
}

@lds_wide = internal addrspace(3) global [4 x float] undef, align 16

; Workgroup barrier with mandatory gfx1151 LDS release/acquire fence (emits s_waitcnt lgkmcnt(0) before s_barrier!)
define internal void @wg_barrier() alwaysinline {
  call void @llvm.amdgcn.sched.barrier(i32 0)
  call void asm sideeffect "s_waitcnt lgkmcnt(0)\0As_barrier", "~{memory}"()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  ret void
}

; ---------- 1B. Wide-K High-Occupancy Q8_0 GEMV (1 WG = 128 threads = 4 waves PER ROW!) ----------
; Ideal for small-N, huge-K matrices like hc_attn_down_inject (N=260, K=8192):
; 260 workgroups across 40 CUs (6.5 WGs/CU), each lane reads 4B -> 16 blocks (512 cols) per step!
define amdgpu_kernel void @gemv_q8_0_wide_w32(
    ptr addrspace(1) noalias readonly %w_q8,
    ptr addrspace(1) noalias readonly %x_f32,
    ptr addrspace(1) noalias writeonly %y_f32,
    i32 %N,
    i32 %K) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x() ; 0..127
  %row   = call i32 @llvm.amdgcn.workgroup.id.x() ; 0..N-1
  %wave  = lshr i32 %tid, 5                      ; 0..3
  %lane  = and i32 %tid, 31                      ; 0..31
  %ok    = icmp ult i32 %row, %N
  br i1 %ok, label %setup, label %exit

setup:
  %nblk    = lshr i32 %K, 5                      ; K / 32
  %nblk64  = zext i32 %nblk to i64
  %row_b   = mul i64 %nblk64, 34
  %row64   = zext i32 %row to i64
  %roff    = mul i64 %row64, %row_b
  %w_row   = getelementptr inbounds i8, ptr addrspace(1) %w_q8, i64 %roff

  ; 8 lanes per Q8_0 block -> 16 blocks per 128-thread WG per step!
  %b0      = lshr i32 %tid, 3                    ; 0..15
  %sl      = and i32 %tid, 7                     ; 0..7
  %q_off4  = shl i32 %sl, 2                      ; 0,4,8,...,28
  %q_off   = add i32 %q_off4, 2
  %q_off64 = zext i32 %q_off to i64
  br label %loop

loop:
  %b   = phi i32 [ %b0, %setup ], [ %b_next, %body ]
  %acc = phi float [ 0.0, %setup ], [ %acc_next, %body ]
  %c   = icmp ult i32 %b, %nblk
  br i1 %c, label %body, label %reduce

body:
  %b64    = zext i32 %b to i64
  %boff   = mul i64 %b64, 34
  %pb     = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  %dh     = load half, ptr addrspace(1) %pb, align 2
  %df     = fpext half %dh to float
  %pq     = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %q_off64
  %q4     = load <4 x i8>, ptr addrspace(1) %pq, align 2
  %q4i    = sext <4 x i8> %q4 to <4 x i32>
  %q4f    = sitofp <4 x i32> %q4i to <4 x float>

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
  %b_next = add i32 %b, 16
  br label %loop

reduce:
  %wsum = call float @w32_sum(float %acc)
  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %wr_lds, label %sync_lds

wr_lds:
  %pl = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 %wave
  store float %wsum, ptr addrspace(3) %pl, align 4
  br label %sync_lds

sync_lds:
  call void @wg_barrier()
  %is_t0 = icmp eq i32 %tid, 0
  br i1 %is_t0, label %wr_out, label %exit

wr_out:
  %p0l = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 0
  %p1l = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 1
  %p2l = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 2
  %p3l = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 3
  %v0l = load float, ptr addrspace(3) %p0l, align 4
  %v1l = load float, ptr addrspace(3) %p1l, align 4
  %v2l = load float, ptr addrspace(3) %p2l, align 4
  %v3l = load float, ptr addrspace(3) %p3l, align 4
  %t01 = fadd float %v0l, %v1l
  %t23 = fadd float %v2l, %v3l
  %tot = fadd float %t01, %t23
  %py  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %row64
  store float %tot, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; ---------- 1C. Wide-K High-Occupancy F32 GEMV (1 WG = 128 threads = 4 waves PER ROW!) ----------
; Ideal for MoE router ffn_gate_inp (N=256, K=2048): 256 WGs, only 4 x global_load_b128/thread!
; (gemv_f32_wide_w32 merged into unified kernel)

; ---------- 1. Wave32 F32 GEMV (4 rows/WG = 128 threads) ----------
; (gemv_f32_w32 merged into unified kernel)

; ---------- 2. Wave32 BF16 GEMV (4 rows/WG = 128 threads) ----------
; (gemv_bf16_w32 merged into unified kernel)

; ---------- 3. Batched Top-8 MoE I4R128 GEMV (1 dispatch for ALL 8 experts!) ----------
; Grid: (8 * N_out / 4) * 128 threads (4 rows/WG).
; Each output row idx = gid*4 + wave -> slot = idx / N_out (0..7), r = idx % N_out.
; Reads expert_id = exp_ids[slot].
; If x_stride == 0: all 8 experts share the same input vector x_in (gate/up).
; If x_stride >  0: expert slot reads x_in + slot * x_stride (down projection!).
define amdgpu_kernel void @gemv_i4r128_exps_w32(
    ptr addrspace(1) noalias readonly %w_exps,
    ptr addrspace(1) noalias readonly %exp_ids,
    ptr addrspace(1) noalias readonly %x_in,
    ptr addrspace(1) noalias writeonly %y_out,
    i32 %N_out,
    i32 %K,
    i32 %x_stride) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %g0   = shl i32 %gid, 2
  %idx  = add i32 %g0, %wave
  %totN = shl i32 %N_out, 3 ; 8 * N_out
  %ok   = icmp ult i32 %idx, %totN
  br i1 %ok, label %setup, label %exit

setup:
  %slot  = udiv i32 %idx, %N_out
  %r     = urem i32 %idx, %N_out
  %sl64  = zext i32 %slot to i64
  %peid  = getelementptr inbounds i32, ptr addrspace(1) %exp_ids, i64 %sl64
  %eid   = load i32, ptr addrspace(1) %peid, align 4

  %nblk  = lshr i32 %K, 7
  %nblk64 = zext i32 %nblk to i64
  %row_b = mul i64 %nblk64, 66
  %N64   = zext i32 %N_out to i64
  %exp_b = mul i64 %N64, %row_b
  %eid64 = zext i32 %eid to i64
  %r64   = zext i32 %r to i64
  %e_off = mul i64 %eid64, %exp_b
  %r_off = mul i64 %r64, %row_b
  %w_off = add i64 %e_off, %r_off
  %w_row = getelementptr inbounds i8, ptr addrspace(1) %w_exps, i64 %w_off

  %xs64  = zext i32 %x_stride to i64
  %x_off = mul i64 %sl64, %xs64
  %x_ptr = getelementptr inbounds float, ptr addrspace(1) %x_in, i64 %x_off

  %l2    = shl i32 %lane, 1
  %l2_64 = zext i32 %l2 to i64
  br label %loop

loop:
  %b   = phi i32 [ 0, %setup ], [ %b_next, %body ]
  %acc = phi float [ 0.0, %setup ], [ %acc_next, %body ]
  %c   = icmp ult i32 %b, %nblk
  br i1 %c, label %body, label %reduce

body:
  %b64   = zext i32 %b to i64
  %boff  = mul i64 %b64, 66
  %pb    = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  %pd    = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 64
  %dh    = load half, ptr addrspace(1) %pd, align 2
  %df    = fpext half %dh to float

  %pq    = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %l2_64
  %raw16 = load i16, ptr addrspace(1) %pq, align 2
  %raw32 = zext i16 %raw16 to i32

  %lo0_u = and i32 %raw32, 15
  %hi0_s = lshr i32 %raw32, 4
  %hi0_u = and i32 %hi0_s, 15
  %b1_u  = lshr i32 %raw32, 8
  %lo1_u = and i32 %b1_u, 15
  %hi1_u = lshr i32 %b1_u, 4

  %fl0 = uitofp i32 %lo0_u to float
  %fl1 = uitofp i32 %lo1_u to float
  %fh0 = uitofp i32 %hi0_u to float
  %fh1 = uitofp i32 %hi1_u to float

  %w_lo0 = fsub float %fl0, 8.0
  %w_lo1 = fsub float %fl1, 8.0
  %w_hi0 = fsub float %fh0, 8.0
  %w_hi1 = fsub float %fh1, 8.0

  %k_blk = shl i32 %b, 7
  %k_lo  = add i32 %k_blk, %l2
  %k_hi  = add i32 %k_lo, 64
  %klo64 = zext i32 %k_lo to i64
  %khi64 = zext i32 %k_hi to i64
  %px_lo = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %klo64
  %px_hi = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %khi64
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
  br label %loop

reduce:
  %tot = call float @w32_sum(float %acc)
  %l0  = icmp eq i32 %lane, 0
  br i1 %l0, label %wr, label %exit

wr:
  %idx64 = zext i32 %idx to i64
  %py = getelementptr inbounds float, ptr addrspace(1) %y_out, i64 %idx64
  store float %tot, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; ---------- 3B. Batched Top-8 MoE .jko Split-Stream I4R128 GEMV (100%-coalesced global_load_b128!) ----------
; Offline .jko layout per expert:
;   w_nibbles: [256, N_out, K/128, 64B] (pure 64-byte aligned, ZERO embedded scales!)
;   w_scales:  [256, N_out, K/128] half
; Handles BOTH K=2048 (16 blocks -> 2 iters of global_load_b128!) AND K=512 (4 blocks -> 1 iter of global_load_b64/b128!)
; Lane l (0..31):
;   For K >= 1024 (nblk >= 8): sub_blk = l>>2 (0..7), chunk = l&3 (16B/lane -> 512B/wave = 1x global_load_b128!)
;   For K == 512  (nblk == 4): sub_blk = l>>3 (0..3), chunk = l&7 (8B/lane  -> 256B/wave = 1x global_load_b64!)
define internal float @jko_dot4_w(i32 %word, <4 x float> %xl, <4 x float> %xh) alwaysinline {
  %b0  = and i32 %word, 255
  %b1s = lshr i32 %word, 8
  %b1  = and i32 %b1s, 255
  %b2s = lshr i32 %word, 16
  %b2  = and i32 %b2s, 255
  %b3  = lshr i32 %word, 24

  %nl0 = and i32 %b0, 15
  %nh0 = lshr i32 %b0, 4
  %nl1 = and i32 %b1, 15
  %nh1 = lshr i32 %b1, 4
  %nl2 = and i32 %b2, 15
  %nh2 = lshr i32 %b2, 4
  %nl3 = and i32 %b3, 15
  %nh3 = lshr i32 %b3, 4

  %nl0f = uitofp i32 %nl0 to float
  %nh0f = uitofp i32 %nh0 to float
  %nl1f = uitofp i32 %nl1 to float
  %nh1f = uitofp i32 %nh1 to float
  %nl2f = uitofp i32 %nl2 to float
  %nh2f = uitofp i32 %nh2 to float
  %nl3f = uitofp i32 %nl3 to float
  %nh3f = uitofp i32 %nh3 to float

  %fl0 = fsub float %nl0f, 8.0
  %fh0 = fsub float %nh0f, 8.0
  %fl1 = fsub float %nl1f, 8.0
  %fh1 = fsub float %nh1f, 8.0
  %fl2 = fsub float %nl2f, 8.0
  %fh2 = fsub float %nh2f, 8.0
  %fl3 = fsub float %nl3f, 8.0
  %fh3 = fsub float %nh3f, 8.0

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

define amdgpu_kernel void @gemv_jko_i4r128_exps_w32(
    ptr addrspace(1) noalias readonly %w_nibbles,
    ptr addrspace(1) noalias readonly %w_scales,
    ptr addrspace(1) noalias readonly %exp_ids,
    ptr addrspace(1) noalias readonly %x_in,
    ptr addrspace(1) noalias writeonly %y_out,
    i32 %N_out,
    i32 %K,
    i32 %x_stride) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %g0   = shl i32 %gid, 2
  %idx  = add i32 %g0, %wave
  %totN = shl i32 %N_out, 3 ; 8 * N_out
  %ok   = icmp ult i32 %idx, %totN
  br i1 %ok, label %setup, label %exit

setup:
  %slot  = udiv i32 %idx, %N_out
  %r     = urem i32 %idx, %N_out
  %sl64  = zext i32 %slot to i64
  %peid  = getelementptr inbounds i32, ptr addrspace(1) %exp_ids, i64 %sl64
  %eid   = load i32, ptr addrspace(1) %peid, align 4

  %nblk   = lshr i32 %K, 7
  %nblk64 = zext i32 %nblk to i64
  %N64    = zext i32 %N_out to i64
  %eid64  = zext i32 %eid to i64
  %r64    = zext i32 %r to i64
  %er     = mul i64 %eid64, %N64
  %row_g  = add i64 %er, %r64
  %blk_g  = mul i64 %row_g, %nblk64
  %nib_g  = shl i64 %blk_g, 6 ; * 64 bytes/block
  %wn_row = getelementptr inbounds i8, ptr addrspace(1) %w_nibbles, i64 %nib_g
  %ws_row = getelementptr inbounds half, ptr addrspace(1) %w_scales, i64 %blk_g

  %xs64   = zext i32 %x_stride to i64
  %x_off  = mul i64 %sl64, %xs64
  %x_ptr  = getelementptr inbounds float, ptr addrspace(1) %x_in, i64 %x_off

  %is_k512 = icmp eq i32 %nblk, 4
  br i1 %is_k512, label %path_k512, label %path_wide

path_k512:
  ; 4 blocks = 256 bytes = 8 bytes (2 x i32) per lane -> ONE 100%-coalesced global_load_b64!
  %sb4   = lshr i32 %lane, 3 ; 0..3
  %ch4   = and i32 %lane, 7  ; 0..7 -> offset 0,8,16,...,56
  %co4   = shl i32 %ch4, 3
  %lb8   = shl i32 %lane, 3
  %lb8_64 = zext i32 %lb8 to i64
  %pq4   = getelementptr inbounds i8, ptr addrspace(1) %wn_row, i64 %lb8_64
  %raw2  = load <2 x i32>, ptr addrspace(1) %pq4, align 8
  %sb4_64 = zext i32 %sb4 to i64
  %pd4   = getelementptr inbounds half, ptr addrspace(1) %ws_row, i64 %sb4_64
  %dh4   = load half, ptr addrspace(1) %pd4, align 2
  %df4   = fpext half %dh4 to float

  %kb4   = shl i32 %sb4, 7
  %kl4   = add i32 %kb4, %co4
  %kh4   = add i32 %kl4, 64
  %kl4_64 = zext i32 %kl4 to i64
  %kh4_64 = zext i32 %kh4 to i64
  %pxl4_0 = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %kl4_64
  %pxh4_0 = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %kh4_64
  %pxl4_1 = getelementptr inbounds float, ptr addrspace(1) %pxl4_0, i64 4
  %pxh4_1 = getelementptr inbounds float, ptr addrspace(1) %pxh4_0, i64 4
  %xl4_0 = load <4 x float>, ptr addrspace(1) %pxl4_0, align 16
  %xh4_0 = load <4 x float>, ptr addrspace(1) %pxh4_0, align 16
  %xl4_1 = load <4 x float>, ptr addrspace(1) %pxl4_1, align 16
  %xh4_1 = load <4 x float>, ptr addrspace(1) %pxh4_1, align 16
  %rw4_0 = extractelement <2 x i32> %raw2, i32 0
  %rw4_1 = extractelement <2 x i32> %raw2, i32 1
  %s4_0  = call float @jko_dot4_w(i32 %rw4_0, <4 x float> %xl4_0, <4 x float> %xh4_0)
  %s4_1  = call float @jko_dot4_w(i32 %rw4_1, <4 x float> %xl4_1, <4 x float> %xh4_1)
  %s4_t  = fadd float %s4_0, %s4_1
  %acc4  = fmul float %df4, %s4_t
  br label %reduce

path_wide:
  ; 8 blocks/iter = 512 bytes = 16 bytes (4 x i32) per lane -> ONE 100%-coalesced global_load_b128!
  %sb8   = lshr i32 %lane, 2 ; 0..7
  %ch8   = and i32 %lane, 3  ; 0..3 -> offset 0,16,32,48
  %co8   = shl i32 %ch8, 4
  %lb16  = shl i32 %lane, 4
  %lb16_64 = zext i32 %lb16 to i64
  br label %wloop

wloop:
  %sb  = phi i32 [ 0, %path_wide ], [ %sb_n, %wbody ]
  %acc = phi float [ 0.0, %path_wide ], [ %acc_n, %wbody ]
  %b   = add i32 %sb, %sb8
  %c   = icmp ult i32 %b, %nblk
  br i1 %c, label %wbody, label %reduce

wbody:
  %sb64   = zext i32 %sb to i64
  %st_off = shl i64 %sb64, 6
  %qo     = add i64 %st_off, %lb16_64
  %pq     = getelementptr inbounds i8, ptr addrspace(1) %wn_row, i64 %qo
  %raw4   = load <4 x i32>, ptr addrspace(1) %pq, align 16
  %b64    = zext i32 %b to i64
  %pd     = getelementptr inbounds half, ptr addrspace(1) %ws_row, i64 %b64
  %dh     = load half, ptr addrspace(1) %pd, align 2
  %df     = fpext half %dh to float

  %kb     = shl i32 %b, 7
  %kl     = add i32 %kb, %co8
  %kh     = add i32 %kl, 64
  %kl64   = zext i32 %kl to i64
  %kh64   = zext i32 %kh to i64
  %pxl0   = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %kl64
  %pxh0   = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %kh64
  %pxl1   = getelementptr inbounds float, ptr addrspace(1) %pxl0, i64 4
  %pxh1   = getelementptr inbounds float, ptr addrspace(1) %pxh0, i64 4
  %pxl2   = getelementptr inbounds float, ptr addrspace(1) %pxl0, i64 8
  %pxh2   = getelementptr inbounds float, ptr addrspace(1) %pxh0, i64 8
  %pxl3   = getelementptr inbounds float, ptr addrspace(1) %pxl0, i64 12
  %pxh3   = getelementptr inbounds float, ptr addrspace(1) %pxh0, i64 12

  %w0 = extractelement <4 x i32> %raw4, i32 0
  %w1 = extractelement <4 x i32> %raw4, i32 1
  %w2 = extractelement <4 x i32> %raw4, i32 2
  %w3 = extractelement <4 x i32> %raw4, i32 3

  %xl0 = load <4 x float>, ptr addrspace(1) %pxl0, align 16
  %xh0 = load <4 x float>, ptr addrspace(1) %pxh0, align 16
  %s0  = call float @jko_dot4_w(i32 %w0, <4 x float> %xl0, <4 x float> %xh0)
  %xl1 = load <4 x float>, ptr addrspace(1) %pxl1, align 16
  %xh1 = load <4 x float>, ptr addrspace(1) %pxh1, align 16
  %s1  = call float @jko_dot4_w(i32 %w1, <4 x float> %xl1, <4 x float> %xh1)
  %xl2 = load <4 x float>, ptr addrspace(1) %pxl2, align 16
  %xh2 = load <4 x float>, ptr addrspace(1) %pxh2, align 16
  %s2  = call float @jko_dot4_w(i32 %w2, <4 x float> %xl2, <4 x float> %xh2)
  %xl3 = load <4 x float>, ptr addrspace(1) %pxl3, align 16
  %xh3 = load <4 x float>, ptr addrspace(1) %pxh3, align 16
  %s3  = call float @jko_dot4_w(i32 %w3, <4 x float> %xl3, <4 x float> %xh3)

  %s01 = fadd float %s0, %s1
  %s23 = fadd float %s2, %s3
  %st  = fadd float %s01, %s23
  %acc_n = call float @llvm.fma.f32(float %df, float %st, float %acc)
  %sb_n  = add i32 %sb, 8
  br label %wloop

reduce:
  %acc_f = phi float [ %acc4, %path_k512 ], [ %acc, %wloop ]
  %tot = call float @w32_sum(float %acc_f)
  %l0  = icmp eq i32 %lane, 0
  br i1 %l0, label %wr, label %exit

wr:
  %idx64 = zext i32 %idx to i64
  %py = getelementptr inbounds float, ptr addrspace(1) %y_out, i64 %idx64
  store float %tot, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; ---------- 4. Batched Wave32 FWHT-128 with Pre-Sign (mode=0) or Post-Sign (mode=1) ----------
; Grid: (n_vecs * (dim / 128)) * 32 threads (1 Wave32 per 128-dim block).
; sign_f16 has length `dim` (wraps per vector via idx % dim).
define amdgpu_kernel void @fwht128_batched_w32(
    ptr addrspace(1) noalias readonly %in_x,
    ptr addrspace(1) noalias readonly %sign_f16,
    ptr addrspace(1) noalias writeonly %out_y,
    i32 %dim,
    i32 %mode) #1 {
entry:
  %lane   = call i32 @llvm.amdgcn.workitem.id.x() ; 0..31
  %blk    = call i32 @llvm.amdgcn.workgroup.id.x()
  %blks_v = lshr i32 %dim, 7
  %local_b = urem i32 %blk, %blks_v
  %g_off  = shl i32 %blk, 7
  %s_off  = shl i32 %local_b, 7
  %l4     = shl i32 %lane, 2
  %g_idx  = add i32 %g_off, %l4
  %s_idx  = add i32 %s_off, %l4
  %g64    = zext i32 %g_idx to i64
  %s64    = zext i32 %s_idx to i64

  %px  = getelementptr inbounds float, ptr addrspace(1) %in_x, i64 %g64
  %v4  = load <4 x float>, ptr addrspace(1) %px, align 16
  %ps  = getelementptr inbounds half, ptr addrspace(1) %sign_f16, i64 %s64
  %sh4 = load <4 x half>, ptr addrspace(1) %ps, align 8
  %sf4 = fpext <4 x half> %sh4 to <4 x float>

  %is_pre = icmp eq i32 %mode, 0
  %in_mul = fmul <4 x float> %v4, %sf4
  %v_use  = select i1 %is_pre, <4 x float> %in_mul, <4 x float> %v4

  %a0 = extractelement <4 x float> %v_use, i32 0
  %a1 = extractelement <4 x float> %v_use, i32 1
  %a2 = extractelement <4 x float> %v_use, i32 2
  %a3 = extractelement <4 x float> %v_use, i32 3

  ; Step 1 & 2 (intra-lane)
  %b0 = fadd float %a0, %a1
  %b1 = fsub float %a0, %a1
  %b2 = fadd float %a2, %a3
  %b3 = fsub float %a2, %a3
  %c0 = fadd float %b0, %b2
  %c1 = fadd float %b1, %b3
  %c2 = fsub float %b0, %b2
  %c3 = fsub float %b1, %b3

  ; Step 4 (XOR 1)
  %m0 = and i32 %lane, 1
  %n0 = icmp ne i32 %m0, 0
  %p0_0 = call float @w32_xor(float %c0, i32 1055)
  %p0_1 = call float @w32_xor(float %c1, i32 1055)
  %p0_2 = call float @w32_xor(float %c2, i32 1055)
  %p0_3 = call float @w32_xor(float %c3, i32 1055)
  %d0a = fadd float %c0, %p0_0
  %d0s = fsub float %p0_0, %c0
  %d0  = select i1 %n0, float %d0s, float %d0a
  %d1a = fadd float %c1, %p0_1
  %d1s = fsub float %p0_1, %c1
  %d1  = select i1 %n0, float %d1s, float %d1a
  %d2a = fadd float %c2, %p0_2
  %d2s = fsub float %p0_2, %c2
  %d2  = select i1 %n0, float %d2s, float %d2a
  %d3a = fadd float %c3, %p0_3
  %d3s = fsub float %p0_3, %c3
  %d3  = select i1 %n0, float %d3s, float %d3a

  ; Step 8 (XOR 2)
  %m1 = and i32 %lane, 2
  %n1 = icmp ne i32 %m1, 0
  %p1_0 = call float @w32_xor(float %d0, i32 2079)
  %p1_1 = call float @w32_xor(float %d1, i32 2079)
  %p1_2 = call float @w32_xor(float %d2, i32 2079)
  %p1_3 = call float @w32_xor(float %d3, i32 2079)
  %e0a = fadd float %d0, %p1_0
  %e0s = fsub float %p1_0, %d0
  %e0  = select i1 %n1, float %e0s, float %e0a
  %e1a = fadd float %d1, %p1_1
  %e1s = fsub float %p1_1, %d1
  %e1  = select i1 %n1, float %e1s, float %e1a
  %e2a = fadd float %d2, %p1_2
  %e2s = fsub float %p1_2, %d2
  %e2  = select i1 %n1, float %e2s, float %e2a
  %e3a = fadd float %d3, %p1_3
  %e3s = fsub float %p1_3, %d3
  %e3  = select i1 %n1, float %e3s, float %e3a

  ; Step 16 (XOR 4)
  %m2 = and i32 %lane, 4
  %n2 = icmp ne i32 %m2, 0
  %p2_0 = call float @w32_xor(float %e0, i32 4127)
  %p2_1 = call float @w32_xor(float %e1, i32 4127)
  %p2_2 = call float @w32_xor(float %e2, i32 4127)
  %p2_3 = call float @w32_xor(float %e3, i32 4127)
  %f0a = fadd float %e0, %p2_0
  %f0s = fsub float %p2_0, %e0
  %f0  = select i1 %n2, float %f0s, float %f0a
  %f1a = fadd float %e1, %p2_1
  %f1s = fsub float %p2_1, %e1
  %f1  = select i1 %n2, float %f1s, float %f1a
  %f2a = fadd float %e2, %p2_2
  %f2s = fsub float %p2_2, %e2
  %f2  = select i1 %n2, float %f2s, float %f2a
  %f3a = fadd float %e3, %p2_3
  %f3s = fsub float %p2_3, %e3
  %f3  = select i1 %n2, float %f3s, float %f3a

  ; Step 32 (XOR 8)
  %m3 = and i32 %lane, 8
  %n3 = icmp ne i32 %m3, 0
  %p3_0 = call float @w32_xor(float %f0, i32 8223)
  %p3_1 = call float @w32_xor(float %f1, i32 8223)
  %p3_2 = call float @w32_xor(float %f2, i32 8223)
  %p3_3 = call float @w32_xor(float %f3, i32 8223)
  %g0a = fadd float %f0, %p3_0
  %g0s = fsub float %p3_0, %f0
  %g0  = select i1 %n3, float %g0s, float %g0a
  %g1a = fadd float %f1, %p3_1
  %g1s = fsub float %p3_1, %f1
  %g1  = select i1 %n3, float %g1s, float %g1a
  %g2a = fadd float %f2, %p3_2
  %g2s = fsub float %p3_2, %f2
  %g2  = select i1 %n3, float %g2s, float %g2a
  %g3a = fadd float %f3, %p3_3
  %g3s = fsub float %p3_3, %f3
  %g3  = select i1 %n3, float %g3s, float %g3a

  ; Step 64 (XOR 16)
  %m4 = and i32 %lane, 16
  %n4 = icmp ne i32 %m4, 0
  %p4_0 = call float @w32_xor16(float %g0)
  %p4_1 = call float @w32_xor16(float %g1)
  %p4_2 = call float @w32_xor16(float %g2)
  %p4_3 = call float @w32_xor16(float %g3)
  %h0a = fadd float %g0, %p4_0
  %h0s = fsub float %p4_0, %g0
  %h0  = select i1 %n4, float %h0s, float %h0a
  %h1a = fadd float %g1, %p4_1
  %h1s = fsub float %p4_1, %g1
  %h1  = select i1 %n4, float %h1s, float %h1a
  %h2a = fadd float %g2, %p4_2
  %h2s = fsub float %p4_2, %g2
  %h2  = select i1 %n4, float %h2s, float %h2a
  %h3a = fadd float %g3, %p4_3
  %h3s = fsub float %p4_3, %g3
  %h3  = select i1 %n4, float %h3s, float %h3a

  %o0 = fmul float %h0, 0x3FB6A09E60000000
  %o1 = fmul float %h1, 0x3FB6A09E60000000
  %o2 = fmul float %h2, 0x3FB6A09E60000000
  %o3 = fmul float %h3, 0x3FB6A09E60000000

  %r0 = insertelement <4 x float> undef, float %o0, i32 0
  %r1 = insertelement <4 x float> %r0, float %o1, i32 1
  %r2 = insertelement <4 x float> %r1, float %o2, i32 2
  %r3 = insertelement <4 x float> %r2, float %o3, i32 3

  %is_post = icmp eq i32 %mode, 1
  %r_post  = fmul <4 x float> %r3, %sf4
  %r_final = select i1 %is_post, <4 x float> %r_post, <4 x float> %r3

  %py = getelementptr inbounds float, ptr addrspace(1) %out_y, i64 %g64
  store <4 x float> %r_final, ptr addrspace(1) %py, align 16
  ret void
}

; ---------- 5. Grouped 4-Stream Hyper-Connection RMSNorm [4, 2048] (128 threads/stream = 4x faster!) ----------
; Grid: 4 workgroups x 128 threads (4 waves/stream, 16 elems/thread via global_load_b128!)
; (hc_rmsnorm_w32 merged into unified kernel)

; ---------- 5B. FUSED HC Up (Q8_0 [8192, 256]) + Sigmoid Gate + 4-Stream Mean Mix! ----------
; Eliminates hc_gate[8192] RAM write/read AND 80 kernel launches/token!
; Grid: (2048 / 4) * 128 threads = 512 WGs x 4 waves -> 1 Wave32 per output i in 0..2047!
; Each Wave32 keeps lo[0..255] (8 floats/lane) in VGPRs ONCE, evaluates all 4 streams s=0..3!
define internal float @q8_dot256_lane(ptr addrspace(1) %row_ptr, i32 %lane, <4 x float> %x0, <4 x float> %x1) alwaysinline {
  ; 32 lanes handle 8 blocks (256 cols): sub_blk = lane >> 2 (0..7), sub_lane = lane & 3 (0..3 -> 8 bytes/lane!)
  %sb     = lshr i32 %lane, 2 ; 0..7
  %sl     = and i32 %lane, 3  ; 0..3 -> offsets 0,8,16,24
  %sb64   = zext i32 %sb to i64
  %boff   = mul i64 %sb64, 34
  %pb     = getelementptr inbounds i8, ptr addrspace(1) %row_ptr, i64 %boff
  %dh     = load half, ptr addrspace(1) %pb, align 2
  %df     = fpext half %dh to float

  %sl8    = shl i32 %sl, 3
  %qo0    = add i32 %sl8, 2
  %qo0_64 = zext i32 %qo0 to i64
  %qo1_64 = add i64 %qo0_64, 4
  %pq0    = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %qo0_64
  %pq1    = getelementptr inbounds i8, ptr addrspace(1) %pb, i64 %qo1_64
  %q0_b   = load <4 x i8>, ptr addrspace(1) %pq0, align 2
  %q1_b   = load <4 x i8>, ptr addrspace(1) %pq1, align 2
  %q0_i   = sext <4 x i8> %q0_b to <4 x i32>
  %q0_f   = sitofp <4 x i32> %q0_i to <4 x float>
  %q1_i   = sext <4 x i8> %q1_b to <4 x i32>
  %q1_f   = sitofp <4 x i32> %q1_i to <4 x float>

  %m0     = fmul <4 x float> %q0_f, %x0
  %m1     = fmul <4 x float> %q1_f, %x1
  %ms     = fadd <4 x float> %m0, %m1
  %e0     = extractelement <4 x float> %ms, i32 0
  %e1     = extractelement <4 x float> %ms, i32 1
  %e2     = extractelement <4 x float> %ms, i32 2
  %e3     = extractelement <4 x float> %ms, i32 3
  %s01    = fadd float %e0, %e1
  %s23    = fadd float %e2, %e3
  %sloc   = fadd float %s01, %s23
  %scaled = fmul float %df, %sloc
  %tot    = call float @w32_sum(float %scaled)
  ret float %tot
}

define amdgpu_kernel void @gemv_q8_0_hc_up_mix_w32(
    ptr addrspace(1) noalias readonly %w_up_q8, ; [8192, 256] Q8_0 (272 bytes/row)
    ptr addrspace(1) noalias readonly %lo_256,  ; [256] float
    ptr addrspace(1) noalias readonly %xn_8192, ; [4, 2048] float
    ptr addrspace(1) noalias writeonly %mixed) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x() ; 0..127 (4 waves)
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %g4   = shl i32 %gid, 2
  %i    = add i32 %g4, %wave ; 0..2047
  %ok   = icmp ult i32 %i, 2048
  br i1 %ok, label %work, label %exit

work:
  ; Load lo_256 ONCE into VGPRs: 8 floats per lane (lane * 8)!
  %l8    = shl i32 %lane, 3
  %l8_64 = zext i32 %l8 to i64
  %px0   = getelementptr inbounds float, ptr addrspace(1) %lo_256, i64 %l8_64
  %px1   = getelementptr inbounds float, ptr addrspace(1) %px0, i64 4
  %x0    = load <4 x float>, ptr addrspace(1) %px0, align 16
  %x1    = load <4 x float>, ptr addrspace(1) %px1, align 16

  %i64   = zext i32 %i to i64
  ; Row stride for K=256 Q8_0 = 8 * 34 = 272 bytes; stream stride = 2048 * 272 = 557056 bytes
  %r0_off = mul i64 %i64, 272
  %rw0   = getelementptr inbounds i8, ptr addrspace(1) %w_up_q8, i64 %r0_off
  %rw1   = getelementptr inbounds i8, ptr addrspace(1) %rw0, i64 557056
  %rw2   = getelementptr inbounds i8, ptr addrspace(1) %rw1, i64 557056
  %rw3   = getelementptr inbounds i8, ptr addrspace(1) %rw2, i64 557056

  %g0    = call float @q8_dot256_lane(ptr addrspace(1) %rw0, i32 %lane, <4 x float> %x0, <4 x float> %x1)
  %g1    = call float @q8_dot256_lane(ptr addrspace(1) %rw1, i32 %lane, <4 x float> %x0, <4 x float> %x1)
  %g2    = call float @q8_dot256_lane(ptr addrspace(1) %rw2, i32 %lane, <4 x float> %x0, <4 x float> %x1)
  %g3    = call float @q8_dot256_lane(ptr addrspace(1) %rw3, i32 %lane, <4 x float> %x0, <4 x float> %x1)

  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %wr, label %exit

wr:
  %pxn0 = getelementptr inbounds float, ptr addrspace(1) %xn_8192, i64 %i64
  %pxn1 = getelementptr inbounds float, ptr addrspace(1) %pxn0, i64 2048
  %pxn2 = getelementptr inbounds float, ptr addrspace(1) %pxn1, i64 2048
  %pxn3 = getelementptr inbounds float, ptr addrspace(1) %pxn2, i64 2048
  %v0   = load float, ptr addrspace(1) %pxn0, align 4
  %v1   = load float, ptr addrspace(1) %pxn1, align 4
  %v2   = load float, ptr addrspace(1) %pxn2, align 4
  %v3   = load float, ptr addrspace(1) %pxn3, align 4
  %sg0  = call float @sigmoid_f32(float %g0)
  %sg1  = call float @sigmoid_f32(float %g1)
  %sg2  = call float @sigmoid_f32(float %g2)
  %sg3  = call float @sigmoid_f32(float %g3)
  %a0   = fmul float %v0, %sg0
  %a1   = call float @llvm.fma.f32(float %v1, float %sg1, float %a0)
  %a2   = call float @llvm.fma.f32(float %v2, float %sg2, float %a1)
  %a3   = call float @llvm.fma.f32(float %v3, float %sg3, float %a2)
  %res  = fmul float %a3, 0.25
  %pm   = getelementptr inbounds float, ptr addrspace(1) %mixed, i64 %i64
  store float %res, ptr addrspace(1) %pm, align 4
  br label %exit

exit:
  ret void
}

; ---------- 6. HC lo/inject post-op: lo[0..255] = silu(x*0.25), inject[256..259] = x*0.25 ----------
; Grid: 1 workgroup x 256 threads (or 260 -> launch 288, workgroup 288? Let's launch 1x256 + handle 256..259 in lanes 0..3!)
; (hc_lo_inject_w32 merged into unified kernel)


; ---------- 8. HC Combine: res_hc[s, i] += (2 * sigmoid(inject[s])) * cur[i] ----------
; Grid: 2048 threads (WG=256)
; (hc_combine_w32 merged into unified kernel)

; ---------- 9. GDN Depthwise Conv1d (k=4) + SiLU + Shift Conv State [8192, 3] ----------
; conv_state layout: [channel][0..2] (3 floats per channel)
; conv_w layout:     [channel][0..3] (GGUF dims=(4, 8192), F32)
; Grid: 8192 threads (WG=256)
define amdgpu_kernel void @gdn_conv_silu_w32(
    ptr addrspace(1) noalias readonly %qkv_in,
    ptr addrspace(1) readonly %conv_state_in,
    ptr addrspace(1) writeonly %conv_state_out,
    ptr addrspace(1) noalias readonly %conv_w,
    ptr addrspace(1) noalias writeonly %qkv_out) #2 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %g256 = shl i32 %gid, 8
  %ch   = add i32 %tid, %g256
  %ch64 = zext i32 %ch to i64

  %pi   = getelementptr inbounds float, ptr addrspace(1) %qkv_in, i64 %ch64
  %x3   = load float, ptr addrspace(1) %pi, align 4

  %st_off = mul i64 %ch64, 3
  %ps0  = getelementptr inbounds float, ptr addrspace(1) %conv_state_in, i64 %st_off
  %ps1  = getelementptr inbounds float, ptr addrspace(1) %ps0, i64 1
  %ps2  = getelementptr inbounds float, ptr addrspace(1) %ps0, i64 2
  %x0   = load float, ptr addrspace(1) %ps0, align 4
  %x1   = load float, ptr addrspace(1) %ps1, align 4
  %x2   = load float, ptr addrspace(1) %ps2, align 4

  ; Shift state into conv_state_out: [x1, x2, x3] (safe when conv_state_in == conv_state_out!)
  %po0  = getelementptr inbounds float, ptr addrspace(1) %conv_state_out, i64 %st_off
  %po1  = getelementptr inbounds float, ptr addrspace(1) %po0, i64 1
  %po2  = getelementptr inbounds float, ptr addrspace(1) %po0, i64 2
  store float %x1, ptr addrspace(1) %po0, align 4
  store float %x2, ptr addrspace(1) %po1, align 4
  store float %x3, ptr addrspace(1) %po2, align 4

  %w_off = shl i64 %ch64, 2
  %pw   = getelementptr inbounds float, ptr addrspace(1) %conv_w, i64 %w_off
  %w4   = load <4 x float>, ptr addrspace(1) %pw, align 16
  %w0   = extractelement <4 x float> %w4, i32 0
  %w1   = extractelement <4 x float> %w4, i32 1
  %w2   = extractelement <4 x float> %w4, i32 2
  %w3   = extractelement <4 x float> %w4, i32 3

  %a0   = fmul float %x0, %w0
  %a1   = call float @llvm.fma.f32(float %x1, float %w1, float %a0)
  %a2   = call float @llvm.fma.f32(float %x2, float %w2, float %a1)
  %a3   = call float @llvm.fma.f32(float %x3, float %w3, float %a2)
  %y    = call float @silu_f32(float %a3)

  %po   = getelementptr inbounds float, ptr addrspace(1) %qkv_out, i64 %ch64
  store float %y, ptr addrspace(1) %po, align 4
  ret void
}

; ---------- 10. GDN 32-Head Delta-Rule Recurrent Step (128x128 state per head!) ----------
; Grid: 32 workgroups (one per V-head h=0..31) x 128 threads (4 Wave32s, each wave handles 32 rows of S[j, 0..127]!).
;Wait: each row j has 128 floats = 4 floats per lane in 1 Wave32!
; All 32 lanes of a Wave32 cooperate on row j using 100% coalesced global_load_b128!!
; Notice: Q (16 heads) and K (16 heads) are L2-normalized on the fly (head_qk = h % 16)!
define amdgpu_kernel void @gdn_delta_step_w32(
    ptr addrspace(1) noalias readonly %qkv_silu,  ; [2048 Q | 2048 K | 4096 V]
    ptr addrspace(1) noalias readonly %ba_64,     ; [32 beta | 32 alpha]
    ptr addrspace(1) noalias readonly %ssm_dt,    ; [32]
    ptr addrspace(1) noalias readonly %ssm_a,     ; [32]
    ptr addrspace(1) readonly %ssm_state_in,      ; [32, 128, 128]
    ptr addrspace(1) writeonly %ssm_state_out,    ; [32, 128, 128] (may alias ssm_state_in)
    ptr addrspace(1) noalias writeonly %gdn_out,  ; [32, 128]
    float %eps) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x() ; 0..127 (4 waves)
  %h     = call i32 @llvm.amdgcn.workgroup.id.x() ; 0..31 (V-head)
  %wave  = lshr i32 %tid, 5                      ; 0..3
  %lane  = and i32 %tid, 31                      ; 0..31
  %l4    = shl i32 %lane, 2                      ; 0,4,8,...,124

  ; Map V-head h (0..31) -> Q/K head hqk = h % 16
  %hqk   = and i32 %h, 15
  %hqk128 = shl i32 %hqk, 7
  %q_off = add i32 %l4, %hqk128
  %k_off = add i32 %q_off, 2048
  %q64   = zext i32 %q_off to i64
  %k64   = zext i32 %k_off to i64

  %pq    = getelementptr inbounds float, ptr addrspace(1) %qkv_silu, i64 %q64
  %pk    = getelementptr inbounds float, ptr addrspace(1) %qkv_silu, i64 %k64
  %qv    = load <4 x float>, ptr addrspace(1) %pq, align 16
  %kv    = load <4 x float>, ptr addrspace(1) %pk, align 16

  ; L2-normalize Q and K across Wave32 (128 elements = 4 per lane!)
  %q2    = fmul <4 x float> %qv, %qv
  %q2_0  = extractelement <4 x float> %q2, i32 0
  %q2_1  = extractelement <4 x float> %q2, i32 1
  %q2_2  = extractelement <4 x float> %q2, i32 2
  %q2_3  = extractelement <4 x float> %q2, i32 3
  %q2s0  = fadd float %q2_0, %q2_1
  %q2s1  = fadd float %q2_2, %q2_3
  %q2l   = fadd float %q2s0, %q2s1
  %q2tot = call float @w32_sum(float %q2l)
  %q2e   = call float @llvm.maxnum.f32(float %q2tot, float %eps)
  %qinv0 = call float @llvm.sqrt.f32(float %q2e)
  ; Apply Q scale = 1 / sqrt(128) right here!
  %qinv  = fdiv float 0x3FB6A09E60000000, %qinv0
  %qinv_v = insertelement <4 x float> undef, float %qinv, i32 0
  %qinv_s = shufflevector <4 x float> %qinv_v, <4 x float> undef, <4 x i32> zeroinitializer
  %q_norm = fmul <4 x float> %qv, %qinv_s

  %k2    = fmul <4 x float> %kv, %kv
  %k2_0  = extractelement <4 x float> %k2, i32 0
  %k2_1  = extractelement <4 x float> %k2, i32 1
  %k2_2  = extractelement <4 x float> %k2, i32 2
  %k2_3  = extractelement <4 x float> %k2, i32 3
  %k2s0  = fadd float %k2_0, %k2_1
  %k2s1  = fadd float %k2_2, %k2_3
  %k2l   = fadd float %k2s0, %k2s1
  %k2tot = call float @w32_sum(float %k2l)
  %k2e   = call float @llvm.maxnum.f32(float %k2tot, float %eps)
  %kinv0 = call float @llvm.sqrt.f32(float %k2e)
  %kinv  = call float @llvm.amdgcn.rcp.f32(float %kinv0)
  %kinv_v = insertelement <4 x float> undef, float %kinv, i32 0
  %kinv_s = shufflevector <4 x float> %kinv_v, <4 x float> undef, <4 x i32> zeroinitializer
  %k_norm = fmul <4 x float> %kv, %kinv_s

  ; Compute scalar beta_h and decay = exp(softplus(alpha_h + dt_h) * a_h)
  %h64   = zext i32 %h to i64
  %pb_h  = getelementptr inbounds float, ptr addrspace(1) %ba_64, i64 %h64
  %ha_idx = add i64 %h64, 32
  %pa_h  = getelementptr inbounds float, ptr addrspace(1) %ba_64, i64 %ha_idx
  %pdt   = getelementptr inbounds float, ptr addrspace(1) %ssm_dt, i64 %h64
  %psa   = getelementptr inbounds float, ptr addrspace(1) %ssm_a, i64 %h64
  %b_raw = load float, ptr addrspace(1) %pb_h, align 4
  %a_raw = load float, ptr addrspace(1) %pa_h, align 4
  %dt_v  = load float, ptr addrspace(1) %pdt, align 4
  %sa_v  = load float, ptr addrspace(1) %psa, align 4

  %beta  = call float @sigmoid_f32(float %b_raw)
  %ab    = fadd float %a_raw, %dt_v
  ; softplus(x) = x > 20 ? x : log(1 + exp(x))
  %ab_big = fcmp ogt float %ab, 20.0
  %ab_exp = call float @fast_exp(float %ab)
  %ab_1p  = fadd float 1.0, %ab_exp
  %ab_sp0 = call float @fast_log(float %ab_1p)
  %ab_sp  = select i1 %ab_big, float %ab, float %ab_sp0
  %g_val  = fmul float %ab_sp, %sa_v
  %decay  = call float @fast_exp(float %g_val)
  %dec_v  = insertelement <4 x float> undef, float %decay, i32 0
  %dec_s  = shufflevector <4 x float> %dec_v, <4 x float> undef, <4 x i32> zeroinitializer

  ; Head base pointers: state = ssm_state (BF16 i16!) + h * 16384, v = qkv_silu + 4096 + h * 128, out = gdn_out + h * 128
  %h16k  = shl i64 %h64, 14
  %st_hi = getelementptr inbounds i16, ptr addrspace(1) %ssm_state_in,  i64 %h16k
  %st_ho = getelementptr inbounds i16, ptr addrspace(1) %ssm_state_out, i64 %h16k
  %h128  = shl i64 %h64, 7
  %v_base_off = add i64 %h128, 4096
  %v_h   = getelementptr inbounds float, ptr addrspace(1) %qkv_silu, i64 %v_base_off
  %out_h = getelementptr inbounds float, ptr addrspace(1) %gdn_out, i64 %h128
  %l4_64 = zext i32 %l4 to i64
  br label %row_loop

row_loop:
  %j   = phi i32 [ %wave, %entry ], [ %j_next, %row_next ]
  %cj  = icmp ult i32 %j, 128
  br i1 %cj, label %row_body, label %done

row_body:
  %j64   = zext i32 %j to i64
  %j128  = shl i64 %j64, 7
  %sj_off = add i64 %j128, %l4_64
  %psji  = getelementptr inbounds i16, ptr addrspace(1) %st_hi, i64 %sj_off
  %psjo  = getelementptr inbounds i16, ptr addrspace(1) %st_ho, i64 %sj_off
  ; Load 4 x BF16 (64-bit instead of 128-bit = 2x less GDN state VRAM traffic!)
  %sv_bf = load <4 x i16>, ptr addrspace(1) %psji, align 8
  %sv_z  = zext <4 x i16> %sv_bf to <4 x i32>
  %sv_sh = shl <4 x i32> %sv_z, <i32 16, i32 16, i32 16, i32 16>
  %sv    = bitcast <4 x i32> %sv_sh to <4 x float>
  %sv_d  = fmul <4 x float> %sv, %dec_s

  ; pred_j = dot(S[j, :], k_norm)
  %sk    = fmul <4 x float> %sv_d, %k_norm
  %sk0   = extractelement <4 x float> %sk, i32 0
  %sk1   = extractelement <4 x float> %sk, i32 1
  %sk2   = extractelement <4 x float> %sk, i32 2
  %sk3   = extractelement <4 x float> %sk, i32 3
  %sk01  = fadd float %sk0, %sk1
  %sk23  = fadd float %sk2, %sk3
  %sk_l  = fadd float %sk01, %sk23
  %pred  = call float @w32_sum(float %sk_l)

  ; delta_j = (v[j] - pred_j) * beta
  %pvj   = getelementptr inbounds float, ptr addrspace(1) %v_h, i64 %j64
  %vj    = load float, ptr addrspace(1) %pvj, align 4
  %diff  = fsub float %vj, %pred
  %del   = fmul float %diff, %beta
  %del_v = insertelement <4 x float> undef, float %del, i32 0
  %del_s = shufflevector <4 x float> %del_v, <4 x float> undef, <4 x i32> zeroinitializer

  ; S_new[j, :] = S_decayed[j, :] + delta_j * k_norm -> round-to-nearest BF16 store!
  %dk    = fmul <4 x float> %del_s, %k_norm
  %sv_n  = fadd <4 x float> %sv_d, %dk
  %sn_i  = bitcast <4 x float> %sv_n to <4 x i32>
  %sn_l  = lshr <4 x i32> %sn_i, <i32 16, i32 16, i32 16, i32 16>
  %sn_b  = and <4 x i32> %sn_l, <i32 1, i32 1, i32 1, i32 1>
  %sn_r0 = add <4 x i32> %sn_i, <i32 32767, i32 32767, i32 32767, i32 32767>
  %sn_r1 = add <4 x i32> %sn_r0, %sn_b
  %sn_hi = lshr <4 x i32> %sn_r1, <i32 16, i32 16, i32 16, i32 16>
  %sn_bf = trunc <4 x i32> %sn_hi to <4 x i16>
  store <4 x i16> %sn_bf, ptr addrspace(1) %psjo, align 8

  ; out[j] = dot(S_new[j, :], q_norm) (q_norm already includes 1/sqrt(128)!)
  %sq    = fmul <4 x float> %sv_n, %q_norm
  %sq0   = extractelement <4 x float> %sq, i32 0
  %sq1   = extractelement <4 x float> %sq, i32 1
  %sq2   = extractelement <4 x float> %sq, i32 2
  %sq3   = extractelement <4 x float> %sq, i32 3
  %sq01  = fadd float %sq0, %sq1
  %sq23  = fadd float %sq2, %sq3
  %sq_l  = fadd float %sq01, %sq23
  %oj    = call float @w32_sum(float %sq_l)

  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %wr_o, label %row_next

wr_o:
  %poj = getelementptr inbounds float, ptr addrspace(1) %out_h, i64 %j64
  store float %oj, ptr addrspace(1) %poj, align 4
  br label %row_next

row_next:
  %j_next = add i32 %j, 4
  br label %row_loop

done:
  ret void
}

; ---------- 11. GDN Output RMSNorm(128) * sigmoid(z) (32 heads) ----------
; Grid: 32 workgroups x 32 threads (1 Wave32 per head, 4 elems/lane!)
; (gdn_norm_gate_w32 merged into unified kernel)

; ---------- 12. QSA Q/K RMSNorm + Partial NeoX RoPE (rot_dim=64) + Store KV Cache ----------
; Grid: 18 workgroups (0..15 = Q heads, 16..17 = K heads) x 32 threads (8 elems/lane of head_dim=256!)
; For Q heads h=0..15: reads interleaved Qcur_full[h*512 .. h*512+255], writes q_out[h*256..],
;   and also copies gate from Qcur_full[h*512+256 .. h*512+511] into gate_out[h*256..]!
; For K heads h=16..17 (kv=0..1): reads k_in[kv*256..], norms, applies RoPE, writes into k_cache[pos, kv, :]!

; Fix 7 + Wave 4 Exp C1: Tri-Mode FP16 / Q8_0 / Q4_0 Paged KV Helpers
;   sc_buf == NULL              -> Mode 0: exact FP16 (2 B/elem)
;   (ptrtoint(sc_buf) & 1) == 0 -> Mode 1: Q8_0 (1 B/elem, 1 FP16 scale / 256-dim head)
;   (ptrtoint(sc_buf) & 1) == 1 -> Mode 2: Q4_0 (0.5 B/elem packed nibbles +8, 1 FP16 scale / 32-dim block)
@lds_q4_k = internal addrspace(3) global [64 x float] undef, align 16

define internal { <4 x float>, <4 x float> } @kv_unpack8_q4_f32(i32 %pk, float %sf) alwaysinline {
  %sv0 = insertelement <4 x float> undef, float %sf, i32 0
  %sv  = shufflevector <4 x float> %sv0, <4 x float> undef, <4 x i32> zeroinitializer
  %v0  = insertelement <4 x i32> undef, i32 %pk, i32 0
  %vb  = shufflevector <4 x i32> %v0, <4 x i32> undef, <4 x i32> zeroinitializer
  %lo  = lshr <4 x i32> %vb, <i32 0, i32 4, i32 8, i32 12>
  %hi  = lshr <4 x i32> %vb, <i32 16, i32 20, i32 24, i32 28>
  %m0  = and <4 x i32> %lo, <i32 15, i32 15, i32 15, i32 15>
  %m1  = and <4 x i32> %hi, <i32 15, i32 15, i32 15, i32 15>
  %d0  = sub nsw <4 x i32> %m0, <i32 8, i32 8, i32 8, i32 8>
  %d1  = sub nsw <4 x i32> %m1, <i32 8, i32 8, i32 8, i32 8>
  %f0  = sitofp <4 x i32> %d0 to <4 x float>
  %f1  = sitofp <4 x i32> %d1 to <4 x float>
  %q0  = fmul <4 x float> %f0, %sv
  %q1  = fmul <4 x float> %f1, %sv
  %t0  = insertvalue { <4 x float>, <4 x float> } undef, <4 x float> %q0, 0
  %t1  = insertvalue { <4 x float>, <4 x float> } %t0,   <4 x float> %q1, 1
  ret { <4 x float>, <4 x float> } %t1
}

define internal { <4 x float>, <4 x float> } @kv_load8_f32(
    ptr addrspace(1) %cache, ptr addrspace(1) %sc_buf, i64 %kv_o, i64 %sc_idx) alwaysinline {
entry:
  %sci   = ptrtoint ptr addrspace(1) %sc_buf to i64
  %is_q  = icmp ne i64 %sci, 0
  br i1 %is_q, label %quant, label %f16
f16:
  %p0 = getelementptr inbounds half, ptr addrspace(1) %cache, i64 %kv_o
  %p1 = getelementptr inbounds half, ptr addrspace(1) %p0, i64 4
  %h0 = load <4 x half>, ptr addrspace(1) %p0, align 8
  %h1 = load <4 x half>, ptr addrspace(1) %p1, align 8
  %f0 = fpext <4 x half> %h0 to <4 x float>
  %f1 = fpext <4 x half> %h1 to <4 x float>
  br label %done
quant:
  %is_q4 = trunc i64 %sci to i1
  br i1 %is_q4, label %q4, label %q8
q8:
  %ps  = getelementptr inbounds half, ptr addrspace(1) %sc_buf, i64 %sc_idx
  %sh  = load half, ptr addrspace(1) %ps, align 2
  %sf  = fpext half %sh to float
  %sv0 = insertelement <4 x float> undef, float %sf, i32 0
  %sv  = shufflevector <4 x float> %sv0, <4 x float> undef, <4 x i32> zeroinitializer
  %q0p = getelementptr inbounds i8, ptr addrspace(1) %cache, i64 %kv_o
  %q1p = getelementptr inbounds i8, ptr addrspace(1) %q0p, i64 4
  %b0  = load <4 x i8>, ptr addrspace(1) %q0p, align 4
  %b1  = load <4 x i8>, ptr addrspace(1) %q1p, align 4
  %i0  = sitofp <4 x i8> %b0 to <4 x float>
  %i1  = sitofp <4 x i8> %b1 to <4 x float>
  %q0  = fmul <4 x float> %i0, %sv
  %q1  = fmul <4 x float> %i1, %sv
  br label %done
q4:
  %sc_cl = and i64 %sci, -2
  %sc_p  = inttoptr i64 %sc_cl to ptr addrspace(1)
  %g32_0 = lshr i64 %kv_o, 5
  %g32   = and i64 %g32_0, 7
  %sc8   = shl i64 %sc_idx, 3
  %sci4  = or i64 %sc8, %g32
  %ps4   = getelementptr inbounds half, ptr addrspace(1) %sc_p, i64 %sci4
  %sh4   = load half, ptr addrspace(1) %ps4, align 2
  %sf4   = fpext half %sh4 to float
  %wo4   = lshr i64 %kv_o, 3
  %pw4   = getelementptr inbounds i32, ptr addrspace(1) %cache, i64 %wo4
  %pk4   = load i32, ptr addrspace(1) %pw4, align 4
  %up4   = call { <4 x float>, <4 x float> } @kv_unpack8_q4_f32(i32 %pk4, float %sf4)
  %u40   = extractvalue { <4 x float>, <4 x float> } %up4, 0
  %u41   = extractvalue { <4 x float>, <4 x float> } %up4, 1
  br label %done
done:
  %r0 = phi <4 x float> [ %f0, %f16 ], [ %q0, %q8 ], [ %u40, %q4 ]
  %r1 = phi <4 x float> [ %f1, %f16 ], [ %q1, %q8 ], [ %u41, %q4 ]
  %t0 = insertvalue { <4 x float>, <4 x float> } undef, <4 x float> %r0, 0
  %t1 = insertvalue { <4 x float>, <4 x float> } %t0,   <4 x float> %r1, 1
  ret { <4 x float>, <4 x float> } %t1
}

define internal { <16 x half>, <16 x half> } @kv_load32_f16(
    ptr addrspace(1) %cache, ptr addrspace(1) %sc_buf, i64 %kv_o, i64 %sc_idx) alwaysinline {
entry:
  %sci  = ptrtoint ptr addrspace(1) %sc_buf to i64
  %is_q = icmp ne i64 %sci, 0
  br i1 %is_q, label %quant, label %f16
f16:
  %p0 = getelementptr inbounds half, ptr addrspace(1) %cache, i64 %kv_o
  %p1 = getelementptr inbounds half, ptr addrspace(1) %p0, i64 8
  %p2 = getelementptr inbounds half, ptr addrspace(1) %p0, i64 16
  %p3 = getelementptr inbounds half, ptr addrspace(1) %p0, i64 24
  %h0 = load <8 x half>, ptr addrspace(1) %p0, align 16
  %h1 = load <8 x half>, ptr addrspace(1) %p1, align 16
  %h2 = load <8 x half>, ptr addrspace(1) %p2, align 16
  %h3 = load <8 x half>, ptr addrspace(1) %p3, align 16
  %fa = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %fb = shufflevector <8 x half> %h2, <8 x half> %h3, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  br label %done
quant:
  %is_q4 = trunc i64 %sci to i1
  br i1 %is_q4, label %q4, label %q8
q8:
  %ps  = getelementptr inbounds half, ptr addrspace(1) %sc_buf, i64 %sc_idx
  %sh  = load half, ptr addrspace(1) %ps, align 2
  %sf  = fpext half %sh to float
  %sv0 = insertelement <8 x float> undef, float %sf, i32 0
  %sv  = shufflevector <8 x float> %sv0, <8 x float> undef, <8 x i32> zeroinitializer
  %qp0 = getelementptr inbounds i8, ptr addrspace(1) %cache, i64 %kv_o
  %qp1 = getelementptr inbounds i8, ptr addrspace(1) %qp0, i64 8
  %qp2 = getelementptr inbounds i8, ptr addrspace(1) %qp0, i64 16
  %qp3 = getelementptr inbounds i8, ptr addrspace(1) %qp0, i64 24
  %b0  = load <8 x i8>, ptr addrspace(1) %qp0, align 8
  %b1  = load <8 x i8>, ptr addrspace(1) %qp1, align 8
  %b2  = load <8 x i8>, ptr addrspace(1) %qp2, align 8
  %b3  = load <8 x i8>, ptr addrspace(1) %qp3, align 8
  %f0  = sitofp <8 x i8> %b0 to <8 x float>
  %f1  = sitofp <8 x i8> %b1 to <8 x float>
  %f2  = sitofp <8 x i8> %b2 to <8 x float>
  %f3  = sitofp <8 x i8> %b3 to <8 x float>
  %m0  = fmul <8 x float> %f0, %sv
  %m1  = fmul <8 x float> %f1, %sv
  %m2  = fmul <8 x float> %f2, %sv
  %m3  = fmul <8 x float> %f3, %sv
  %q0  = fptrunc <8 x float> %m0 to <8 x half>
  %q1  = fptrunc <8 x float> %m1 to <8 x half>
  %q2  = fptrunc <8 x float> %m2 to <8 x half>
  %q3  = fptrunc <8 x float> %m3 to <8 x half>
  %qa  = shufflevector <8 x half> %q0, <8 x half> %q1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %qb  = shufflevector <8 x half> %q2, <8 x half> %q3, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  br label %done
q4:
  %sc_cl = and i64 %sci, -2
  %sc_p  = inttoptr i64 %sc_cl to ptr addrspace(1)
  %g32_0 = lshr i64 %kv_o, 5
  %g32   = and i64 %g32_0, 7
  %sc8   = shl i64 %sc_idx, 3
  %sci4  = or i64 %sc8, %g32
  %ps4   = getelementptr inbounds half, ptr addrspace(1) %sc_p, i64 %sci4
  %sh4   = load half, ptr addrspace(1) %ps4, align 2
  %sf4   = fpext half %sh4 to float
  %wo4   = lshr i64 %kv_o, 3
  %pw4   = getelementptr inbounds i32, ptr addrspace(1) %cache, i64 %wo4
  %pkv   = load <4 x i32>, ptr addrspace(1) %pw4, align 16
  br label %q4_lp
q4_lp:
  %qi = phi i32 [ 0, %q4 ], [ %qi_n, %q4_lp ]
  %a0 = phi <8 x half> [ undef, %q4 ], [ %a0_n, %q4_lp ]
  %a1 = phi <8 x half> [ undef, %q4 ], [ %a1_n, %q4_lp ]
  %a2 = phi <8 x half> [ undef, %q4 ], [ %a2_n, %q4_lp ]
  %a3 = phi <8 x half> [ undef, %q4 ], [ %a3_n, %q4_lp ]
  %wi = extractelement <4 x i32> %pkv, i32 %qi
  %ui = call { <4 x float>, <4 x float> } @kv_unpack8_q4_f32(i32 %wi, float %sf4)
  %xa = extractvalue { <4 x float>, <4 x float> } %ui, 0
  %xb = extractvalue { <4 x float>, <4 x float> } %ui, 1
  %ha = fptrunc <4 x float> %xa to <4 x half>
  %hb = fptrunc <4 x float> %xb to <4 x half>
  %gh = shufflevector <4 x half> %ha, <4 x half> %hb, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %e0 = icmp eq i32 %qi, 0
  %e1 = icmp eq i32 %qi, 1
  %e2 = icmp eq i32 %qi, 2
  %a0_n = select i1 %e0, <8 x half> %gh, <8 x half> %a0
  %a1_n = select i1 %e1, <8 x half> %gh, <8 x half> %a1
  %a2_n = select i1 %e2, <8 x half> %gh, <8 x half> %a2
  %a3_n = select i1 %e2, <8 x half> %a3, <8 x half> %gh
  %qi_n = add i32 %qi, 1
  %qgo  = icmp ult i32 %qi_n, 4
  br i1 %qgo, label %q4_lp, label %q4_p
q4_p:
  %q4a = shufflevector <8 x half> %a0_n, <8 x half> %a1_n, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %q4b = shufflevector <8 x half> %a2_n, <8 x half> %a3_n, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  br label %done
done:
  %ra = phi <16 x half> [ %fa, %f16 ], [ %qa, %q8 ], [ %q4a, %q4_p ]
  %rb = phi <16 x half> [ %fb, %f16 ], [ %qb, %q8 ], [ %q4b, %q4_p ]
  %r0 = insertvalue { <16 x half>, <16 x half> } undef, <16 x half> %ra, 0
  %r1 = insertvalue { <16 x half>, <16 x half> } %r0,   <16 x half> %rb, 1
  ret { <16 x half>, <16 x half> } %r1
}

define internal i32 @kv_f32_to_u4(float %v, float %inv_sc) alwaysinline {
  %s  = fmul float %v, %inv_sc
  %r  = call float @llvm.rint.f32(float %s)
  %c1 = call float @llvm.maxnum.f32(float %r, float -7.0)
  %c2 = call float @llvm.minnum.f32(float %c1, float 7.0)
  %qi = fptosi float %c2 to i32
  %u4 = add i32 %qi, 8
  ret i32 %u4
}

define internal void @kv_store_q4_vec8(
    <4 x float> %v0, <4 x float> %v1,
    ptr addrspace(1) %cache, ptr addrspace(1) %sc_clean,
    i64 %c_off, i64 %sc_idx, i32 %lane) alwaysinline {
entry:
  %e0 = extractelement <4 x float> %v0, i32 0
  %e1 = extractelement <4 x float> %v0, i32 1
  %e2 = extractelement <4 x float> %v0, i32 2
  %e3 = extractelement <4 x float> %v0, i32 3
  %e4 = extractelement <4 x float> %v1, i32 0
  %e5 = extractelement <4 x float> %v1, i32 1
  %e6 = extractelement <4 x float> %v1, i32 2
  %e7 = extractelement <4 x float> %v1, i32 3
  %a0 = call float @llvm.fabs.f32(float %e0)
  %a1 = call float @llvm.fabs.f32(float %e1)
  %a2 = call float @llvm.fabs.f32(float %e2)
  %a3 = call float @llvm.fabs.f32(float %e3)
  %a4 = call float @llvm.fabs.f32(float %e4)
  %a5 = call float @llvm.fabs.f32(float %e5)
  %a6 = call float @llvm.fabs.f32(float %e6)
  %a7 = call float @llvm.fabs.f32(float %e7)
  %m01 = call float @llvm.maxnum.f32(float %a0, float %a1)
  %m23 = call float @llvm.maxnum.f32(float %a2, float %a3)
  %m45 = call float @llvm.maxnum.f32(float %a4, float %a5)
  %m67 = call float @llvm.maxnum.f32(float %a6, float %a7)
  %m03 = call float @llvm.maxnum.f32(float %m01, float %m23)
  %m47 = call float @llvm.maxnum.f32(float %m45, float %m67)
  %ml  = call float @llvm.maxnum.f32(float %m03, float %m47)
  ; 4-lane subgroup max (lanes 4g..4g+3 = 32-dim group g!)
  %x1  = call float @w32_xor(float %ml, i32 1055)
  %mx1 = call float @llvm.maxnum.f32(float %ml, float %x1)
  %x2  = call float @w32_xor(float %mx1, i32 2079)
  %bmx = call float @llvm.maxnum.f32(float %mx1, float %x2)
  %sc  = fmul float %bmx, 0x3FC24924A0000000 ; 1/7
  %gt0 = fcmp ogt float %bmx, 0.0
  %iv0 = fdiv float 7.0, %bmx
  %inv = select i1 %gt0, float %iv0, float 0.0
  %l3  = and i32 %lane, 3
  %isg = icmp eq i32 %l3, 0
  br i1 %isg, label %wr_sc, label %pack
wr_sc:
  %g   = lshr i32 %lane, 2
  %g64 = zext i32 %g to i64
  %s8  = shl i64 %sc_idx, 3
  %si  = or i64 %s8, %g64
  %psc = getelementptr inbounds half, ptr addrspace(1) %sc_clean, i64 %si
  %sch = fptrunc float %sc to half
  store half %sch, ptr addrspace(1) %psc, align 2
  br label %pack
pack:
  %q0  = call i32 @kv_f32_to_u4(float %e0, float %inv)
  %q1  = call i32 @kv_f32_to_u4(float %e1, float %inv)
  %q2  = call i32 @kv_f32_to_u4(float %e2, float %inv)
  %q3  = call i32 @kv_f32_to_u4(float %e3, float %inv)
  %q4  = call i32 @kv_f32_to_u4(float %e4, float %inv)
  %q5  = call i32 @kv_f32_to_u4(float %e5, float %inv)
  %q6  = call i32 @kv_f32_to_u4(float %e6, float %inv)
  %q7  = call i32 @kv_f32_to_u4(float %e7, float %inv)
  %p1  = shl i32 %q1, 4
  %p2  = shl i32 %q2, 8
  %p3  = shl i32 %q3, 12
  %p4  = shl i32 %q4, 16
  %p5  = shl i32 %q5, 20
  %p6  = shl i32 %q6, 24
  %p7  = shl i32 %q7, 28
  %w01 = or i32 %q0, %p1
  %w23 = or i32 %p2, %p3
  %w45 = or i32 %p4, %p5
  %w67 = or i32 %p6, %p7
  %w03 = or i32 %w01, %w23
  %w47 = or i32 %w45, %w67
  %pk  = or i32 %w03, %w47
  %wo0 = lshr i64 %c_off, 3
  %l64 = zext i32 %lane to i64
  %wo  = add i64 %wo0, %l64
  %pw  = getelementptr inbounds i32, ptr addrspace(1) %cache, i64 %wo
  store i32 %pk, ptr addrspace(1) %pw, align 4
  ret void
}

define internal i8 @kv_f32_to_i8(float %v, float %inv_sc) alwaysinline {
  %s  = fmul float %v, %inv_sc
  %r  = call float @llvm.rint.f32(float %s)
  %c1 = call float @llvm.maxnum.f32(float %r, float -127.0)
  %c2 = call float @llvm.minnum.f32(float %c1, float 127.0)
  %q  = fptosi float %c2 to i8
  ret i8 %q
}

define internal void @qsa_do_kv_write(
    ptr addrspace(1) %p_ksrc, ptr addrspace(1) %p_vsrc, ptr addrspace(1) %k_norm,
    ptr addrspace(1) %k_cache, ptr addrspace(1) %v_cache,
    ptr addrspace(1) %k_sc, ptr addrspace(1) %v_sc,
    i64 %c_off, i64 %sc_idx, i32 %lane, i32 %rpos, float %eps) alwaysinline {
entry:
  %ksc_i  = ptrtoint ptr addrspace(1) %k_sc to i64
  %vsc_i  = ptrtoint ptr addrspace(1) %v_sc to i64
  %is_q8  = icmp ne i64 %ksc_i, 0
  %is_q4  = trunc i64 %ksc_i to i1
  %ksc_cl = and i64 %ksc_i, -2
  %vsc_cl = and i64 %vsc_i, -2
  %k_sc_c = inttoptr i64 %ksc_cl to ptr addrspace(1)
  %v_sc_c = inttoptr i64 %vsc_cl to ptr addrspace(1)
  %p_kdst = getelementptr inbounds half, ptr addrspace(1) %k_cache, i64 %c_off
  %p_vdst = getelementptr inbounds half, ptr addrspace(1) %v_cache, i64 %c_off
  %p_k8   = getelementptr inbounds i8,   ptr addrspace(1) %k_cache, i64 %c_off
  %p_v8   = getelementptr inbounds i8,   ptr addrspace(1) %v_cache, i64 %c_off
  br label %k_ss_loop

k_ss_loop:
  %ki   = phi i32 [ %lane, %entry ], [ %ki_next, %k_ss_next ]
  %kss  = phi float [ 0.0, %entry ], [ %kss_next, %k_ss_next ]
  %vamx = phi float [ 0.0, %entry ], [ %vamx_n, %k_ss_next ]
  %kc   = icmp ult i32 %ki, 256
  br i1 %kc, label %k_ss_body, label %v_done

k_ss_body:
  %ki64 = zext i32 %ki to i64
  %pk   = getelementptr inbounds float, ptr addrspace(1) %p_ksrc, i64 %ki64
  %pv   = getelementptr inbounds float, ptr addrspace(1) %p_vsrc, i64 %ki64
  %vk   = load float, ptr addrspace(1) %pk, align 4
  %vv   = load float, ptr addrspace(1) %pv, align 4
  %kss_next = call float @llvm.fma.f32(float %vk, float %vk, float %kss)
  br i1 %is_q8, label %v_q8_max, label %v_f16_st

v_f16_st:
  %pvd  = getelementptr inbounds half, ptr addrspace(1) %p_vdst, i64 %ki64
  %vvh  = fptrunc float %vv to half
  store half %vvh, ptr addrspace(1) %pvd, align 2
  br label %k_ss_next

v_q8_max:
  %vab  = call float @llvm.fabs.f32(float %vv)
  %vam  = call float @llvm.maxnum.f32(float %vamx, float %vab)
  br label %k_ss_next

k_ss_next:
  %vamx_n  = phi float [ %vamx, %v_f16_st ], [ %vam, %v_q8_max ]
  %ki_next = add i32 %ki, 32
  br label %k_ss_loop, !llvm.loop !0

v_done:
  br i1 %is_q8, label %v_q_disp, label %k_norm_rope

v_q_disp:
  br i1 %is_q4, label %v_q4_st, label %v_q8_store_prep

v_q4_st:
  %vl8    = shl i32 %lane, 3
  %vl8_64 = zext i32 %vl8 to i64
  %pv4a   = getelementptr inbounds float, ptr addrspace(1) %p_vsrc, i64 %vl8_64
  %pv4b   = getelementptr inbounds float, ptr addrspace(1) %pv4a, i64 4
  %vv4a   = load <4 x float>, ptr addrspace(1) %pv4a, align 16
  %vv4b   = load <4 x float>, ptr addrspace(1) %pv4b, align 16
  call void @kv_store_q4_vec8(<4 x float> %vv4a, <4 x float> %vv4b, ptr addrspace(1) %v_cache, ptr addrspace(1) %v_sc_c, i64 %c_off, i64 %sc_idx, i32 %lane)
  br label %k_norm_rope

v_q8_store_prep:
  %vmax = call float @w32_max(float %vamx)
  %vsc  = fmul float %vmax, 0x3F80204080000000
  %vgt0 = fcmp ogt float %vmax, 0.0
  %vinv0 = fdiv float 127.0, %vmax
  %vinv = select i1 %vgt0, float %vinv0, float 0.0
  %vl0  = icmp eq i32 %lane, 0
  br i1 %vl0, label %v_wr_sc, label %v_q8_loop

v_wr_sc:
  %pvsc = getelementptr inbounds half, ptr addrspace(1) %v_sc, i64 %sc_idx
  %vsch = fptrunc float %vsc to half
  store half %vsch, ptr addrspace(1) %pvsc, align 2
  br label %v_q8_loop

v_q8_loop:
  %vi  = phi i32 [ %lane, %v_q8_store_prep ], [ %lane, %v_wr_sc ], [ %vi_n, %v_q8_body ]
  %vc  = icmp ult i32 %vi, 256
  br i1 %vc, label %v_q8_body, label %k_norm_rope

v_q8_body:
  %vi64 = zext i32 %vi to i64
  %pvq  = getelementptr inbounds float, ptr addrspace(1) %p_vsrc, i64 %vi64
  %vvq  = load float, ptr addrspace(1) %pvq, align 4
  %vq8  = call i8 @kv_f32_to_i8(float %vvq, float %vinv)
  %pvd8 = getelementptr inbounds i8, ptr addrspace(1) %p_v8, i64 %vi64
  store i8 %vq8, ptr addrspace(1) %pvd8, align 1
  %vi_n = add i32 %vi, 32
  br label %v_q8_loop, !llvm.loop !0

k_norm_rope:
  %ktot = call float @w32_sum(float %kss)
  %kmn  = fmul float %ktot, 0x3F70000000000000
  %kme  = fadd float %kmn, %eps
  %ksq  = call float @llvm.sqrt.f32(float %kme)
  %kinv = call float @llvm.amdgcn.rcp.f32(float %ksq)

  %kl64  = zext i32 %lane to i64
  %kl32  = add i64 %kl64, 32
  %pk0   = getelementptr inbounds float, ptr addrspace(1) %p_ksrc, i64 %kl64
  %pk1   = getelementptr inbounds float, ptr addrspace(1) %p_ksrc, i64 %kl32
  %pkw0  = getelementptr inbounds float, ptr addrspace(1) %k_norm, i64 %kl64
  %pkw1  = getelementptr inbounds float, ptr addrspace(1) %k_norm, i64 %kl32
  %kx0   = load float, ptr addrspace(1) %pk0, align 4
  %kx1   = load float, ptr addrspace(1) %pk1, align 4
  %kw0   = load float, ptr addrspace(1) %pkw0, align 4
  %kw1   = load float, ptr addrspace(1) %pkw1, align 4
  %knx0  = fmul float %kx0, %kinv
  %knx1  = fmul float %kx1, %kinv
  %krx0  = fmul float %knx0, %kw0
  %krx1  = fmul float %knx1, %kw1

  %klf   = uitofp i32 %lane to float
  %kexpa = fmul float %klf, -0.5036904890924475
  %kfreq = call float @fast_exp(float %kexpa)
  %kposf = uitofp i32 %rpos to float
  %kang  = fmul float %kposf, %kfreq
  %kangt = fmul float %kang, 0x3FC45F3060000000
  %kangf = call float @llvm.floor.f32(float %kangt)
  %kangr = fsub float %kangt, %kangf
  %kca   = call float @llvm.amdgcn.cos.f32(float %kangr)
  %ksa   = call float @llvm.amdgcn.sin.f32(float %kangr)

  %rk0_a = fmul float %krx0, %kca
  %rk0_b = fmul float %krx1, %ksa
  %rk0   = fsub float %rk0_a, %rk0_b
  %rk1_a = fmul float %krx0, %ksa
  %rk1   = call float @llvm.fma.f32(float %krx1, float %kca, float %rk1_a)
  br i1 %is_q8, label %k_q_disp, label %k_f16_st

k_q_disp:
  br i1 %is_q4, label %k_q4_st, label %k_q8_max_init

k_q4_st:
  %plk0 = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_q4_k, i32 0, i32 %lane
  %kl32i = add i32 %lane, 32
  %plk1 = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_q4_k, i32 0, i32 %kl32i
  store float %rk0, ptr addrspace(3) %plk0, align 4
  store float %rk1, ptr addrspace(3) %plk1, align 4
  call void @wg_barrier()
  %is_krot = icmp ult i32 %lane, 8
  br i1 %is_krot, label %k_q4_from_lds, label %k_q4_from_glb

k_q4_from_lds:
  %lk8  = shl i32 %lane, 3
  %plka = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_q4_k, i32 0, i32 %lk8
  %plkb = getelementptr inbounds float, ptr addrspace(3) %plka, i32 4
  %kv4l0 = load <4 x float>, ptr addrspace(3) %plka, align 16
  %kv4l1 = load <4 x float>, ptr addrspace(3) %plkb, align 16
  br label %k_q4_commit

k_q4_from_glb:
  %gk8    = shl i32 %lane, 3
  %gk8_64 = zext i32 %gk8 to i64
  %pgka   = getelementptr inbounds float, ptr addrspace(1) %p_ksrc, i64 %gk8_64
  %pgkb   = getelementptr inbounds float, ptr addrspace(1) %pgka, i64 4
  %pgwa   = getelementptr inbounds float, ptr addrspace(1) %k_norm, i64 %gk8_64
  %pgwb   = getelementptr inbounds float, ptr addrspace(1) %pgwa, i64 4
  %kraw0  = load <4 x float>, ptr addrspace(1) %pgka, align 16
  %kraw1  = load <4 x float>, ptr addrspace(1) %pgkb, align 16
  %kwv0   = load <4 x float>, ptr addrspace(1) %pgwa, align 16
  %kwv1   = load <4 x float>, ptr addrspace(1) %pgwb, align 16
  %kinv4_0 = insertelement <4 x float> undef, float %kinv, i32 0
  %kinvs   = shufflevector <4 x float> %kinv4_0, <4 x float> undef, <4 x i32> zeroinitializer
  %kn0    = fmul <4 x float> %kraw0, %kinvs
  %kn1    = fmul <4 x float> %kraw1, %kinvs
  %kv4g0  = fmul <4 x float> %kn0, %kwv0
  %kv4g1  = fmul <4 x float> %kn1, %kwv1
  br label %k_q4_commit

k_q4_commit:
  %kv4a = phi <4 x float> [ %kv4l0, %k_q4_from_lds ], [ %kv4g0, %k_q4_from_glb ]
  %kv4b = phi <4 x float> [ %kv4l1, %k_q4_from_lds ], [ %kv4g1, %k_q4_from_glb ]
  call void @kv_store_q4_vec8(<4 x float> %kv4a, <4 x float> %kv4b, ptr addrspace(1) %k_cache, ptr addrspace(1) %k_sc_c, i64 %c_off, i64 %sc_idx, i32 %lane)
  br label %ret_blk

k_f16_st:
  %pkd0  = getelementptr inbounds half, ptr addrspace(1) %p_kdst, i64 %kl64
  %pkd1  = getelementptr inbounds half, ptr addrspace(1) %p_kdst, i64 %kl32
  %rk0h  = fptrunc float %rk0 to half
  %rk1h  = fptrunc float %rk1 to half
  store half %rk0h, ptr addrspace(1) %pkd0, align 2
  store half %rk1h, ptr addrspace(1) %pkd1, align 2
  %kj0   = add i32 %lane, 64
  br label %k_tail

k_tail:
  %kj  = phi i32 [ %kj0, %k_f16_st ], [ %kj_next, %k_tail_body ]
  %kcj = icmp ult i32 %kj, 256
  br i1 %kcj, label %k_tail_body, label %ret_blk

k_tail_body:
  %kj64 = zext i32 %kj to i64
  %pks  = getelementptr inbounds float, ptr addrspace(1) %p_ksrc, i64 %kj64
  %pkws = getelementptr inbounds float, ptr addrspace(1) %k_norm, i64 %kj64
  %pkd  = getelementptr inbounds half,  ptr addrspace(1) %p_kdst, i64 %kj64
  %kvv  = load float, ptr addrspace(1) %pks, align 4
  %kwv  = load float, ptr addrspace(1) %pkws, align 4
  %knv  = fmul float %kvv, %kinv
  %kov  = fmul float %knv, %kwv
  %kovh = fptrunc float %kov to half
  store half %kovh, ptr addrspace(1) %pkd, align 2
  %kj_next = add i32 %kj, 32
  br label %k_tail, !llvm.loop !0

k_q8_max_init:
  %ka0  = call float @llvm.fabs.f32(float %rk0)
  %ka1  = call float @llvm.fabs.f32(float %rk1)
  %kam0 = call float @llvm.maxnum.f32(float %ka0, float %ka1)
  %kmj0 = add i32 %lane, 64
  br label %k_q8_max_loop

k_q8_max_loop:
  %kmj  = phi i32 [ %kmj0, %k_q8_max_init ], [ %kmj_n, %k_q8_max_body ]
  %kam  = phi float [ %kam0, %k_q8_max_init ], [ %kam_n, %k_q8_max_body ]
  %ckm  = icmp ult i32 %kmj, 256
  br i1 %ckm, label %k_q8_max_body, label %k_q8_store_prep

k_q8_max_body:
  %km64 = zext i32 %kmj to i64
  %pkm  = getelementptr inbounds float, ptr addrspace(1) %p_ksrc, i64 %km64
  %pkwm = getelementptr inbounds float, ptr addrspace(1) %k_norm, i64 %km64
  %kvm  = load float, ptr addrspace(1) %pkm, align 4
  %kwm  = load float, ptr addrspace(1) %pkwm, align 4
  %knm  = fmul float %kvm, %kinv
  %kom  = fmul float %knm, %kwm
  %koab = call float @llvm.fabs.f32(float %kom)
  %kam_n = call float @llvm.maxnum.f32(float %kam, float %koab)
  %kmj_n = add i32 %kmj, 32
  br label %k_q8_max_loop, !llvm.loop !0

k_q8_store_prep:
  %kmax  = call float @w32_max(float %kam)
  %ksc   = fmul float %kmax, 0x3F80204080000000
  %kgt0  = fcmp ogt float %kmax, 0.0
  %kinv0 = fdiv float 127.0, %kmax
  %kinvq = select i1 %kgt0, float %kinv0, float 0.0
  %kl0   = icmp eq i32 %lane, 0
  br i1 %kl0, label %k_wr_sc, label %k_q8_st0

k_wr_sc:
  %pksc = getelementptr inbounds half, ptr addrspace(1) %k_sc, i64 %sc_idx
  %ksch = fptrunc float %ksc to half
  store half %ksch, ptr addrspace(1) %pksc, align 2
  br label %k_q8_st0

k_q8_st0:
  %q_rk0 = call i8 @kv_f32_to_i8(float %rk0, float %kinvq)
  %q_rk1 = call i8 @kv_f32_to_i8(float %rk1, float %kinvq)
  %pk8_0 = getelementptr inbounds i8, ptr addrspace(1) %p_k8, i64 %kl64
  %pk8_1 = getelementptr inbounds i8, ptr addrspace(1) %p_k8, i64 %kl32
  store i8 %q_rk0, ptr addrspace(1) %pk8_0, align 1
  store i8 %q_rk1, ptr addrspace(1) %pk8_1, align 1
  %kqj0  = add i32 %lane, 64
  br label %k_q8_tail

k_q8_tail:
  %kqj  = phi i32 [ %kqj0, %k_q8_st0 ], [ %kqj_n, %k_q8_tbody ]
  %ckq  = icmp ult i32 %kqj, 256
  br i1 %ckq, label %k_q8_tbody, label %ret_blk

k_q8_tbody:
  %kq64 = zext i32 %kqj to i64
  %pkqs = getelementptr inbounds float, ptr addrspace(1) %p_ksrc, i64 %kq64
  %pkqw = getelementptr inbounds float, ptr addrspace(1) %k_norm, i64 %kq64
  %kvq  = load float, ptr addrspace(1) %pkqs, align 4
  %kwq  = load float, ptr addrspace(1) %pkqw, align 4
  %knq  = fmul float %kvq, %kinv
  %koq  = fmul float %knq, %kwq
  %q_ko = call i8 @kv_f32_to_i8(float %koq, float %kinvq)
  %pk8t = getelementptr inbounds i8, ptr addrspace(1) %p_k8, i64 %kq64
  store i8 %q_ko, ptr addrspace(1) %pk8t, align 1
  %kqj_n = add i32 %kqj, 32
  br label %k_q8_tail, !llvm.loop !0

ret_blk:
  ret void
}

define amdgpu_kernel void @qsa_qk_norm_rope_w32(
    ptr addrspace(1) noalias readonly %q_full_all,  ; [B, 16, 2, 256] interleaved [Q|gate]
    ptr addrspace(1) noalias readonly %k_in_all,    ; [B, 2, 256]
    ptr addrspace(1) noalias readonly %v_in_all,    ; [B, 2, 256]
    ptr addrspace(1) noalias readonly %q_norm,      ; [256]
    ptr addrspace(1) noalias readonly %k_norm,      ; [256]
    ptr addrspace(1) noalias writeonly %q_out_all,  ; [B, 16, 256]
    ptr addrspace(1) noalias writeonly %gate_out_all,; [B, 16, 256]
    ptr addrspace(1) %k_cache,                      ; [num_pages*16, 2, 256] FP16 Paged KV pool
    ptr addrspace(1) %v_cache,                      ; [num_pages*16, 2, 256] FP16 Paged KV pool
    ptr addrspace(1) noalias writeonly %k_sc,
    ptr addrspace(1) noalias writeonly %v_sc,
    ptr addrspace(1) noalias readonly %page_table_in,; [max_pages] or [S, max_pages] i32 page map
    ptr addrspace(1) noalias readonly %cb_meta,     ; NULL = single-session, non-NULL = cbatch
    i32 %base_pos,                                  ; single: base_pos | (q_f16<<31); cbatch: max_pages
    float %eps,
    i32 %branch_split) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x() ; 0..31
  %wgt  = call i32 @llvm.amdgcn.workgroup.id.x() ; 0..(B*18-1)
  %b    = udiv i32 %wgt, 18
  %wg   = urem i32 %wgt, 18
  %b64  = zext i32 %b to i64
  %is_cb = icmp ne ptr addrspace(1) %cb_meta, null
  br i1 %is_cb, label %cb_setup, label %ss_setup

cb_setup:
  %i_si  = add i64 %b64, 256
  %i_po  = add i64 %b64, 768
  %psid  = getelementptr inbounds i32, ptr addrspace(1) %cb_meta, i64 %i_si
  %ppos  = getelementptr inbounds i32, ptr addrspace(1) %cb_meta, i64 %i_po
  %sid   = load i32, ptr addrspace(1) %psid, align 4
  %cb_p  = load i32, ptr addrspace(1) %ppos, align 4
  %sid64 = zext i32 %sid to i64
  %mp64  = zext i32 %base_pos to i64
  %pt_o  = mul i64 %sid64, %mp64
  %pt_cb = getelementptr inbounds i32, ptr addrspace(1) %page_table_in, i64 %pt_o
  br label %setup_done

ss_setup:
  %q_f16_s = icmp slt i32 %base_pos, 0
  %bp_m  = and i32 %base_pos, 2147483647
  %pos_s = add i32 %bp_m, %b ; physical KV write slot
  %bs_on = icmp ne i32 %branch_split, 0
  %ge_bs = icmp uge i32 %b, %branch_split
  %is_b  = and i1 %bs_on, %ge_bs
  %b_adj0 = sub i32 %b, %branch_split
  %b_adj  = add i32 %b_adj0, 1
  %b_rope = select i1 %is_b, i32 %b_adj, i32 %b
  %rpos_s = add i32 %bp_m, %b_rope ; logical RoPE position (Branch B starts at base_pos+1!)
  br label %setup_done

setup_done:
  %page_table = phi ptr addrspace(1) [ %pt_cb, %cb_setup ], [ %page_table_in, %ss_setup ]
  %pos   = phi i32 [ %cb_p, %cb_setup ], [ %pos_s, %ss_setup ]
  %rpos  = phi i32 [ %cb_p, %cb_setup ], [ %rpos_s, %ss_setup ]
  %q_f16 = phi i1  [ false, %cb_setup ], [ %q_f16_s, %ss_setup ]
  %b8k  = shl i64 %b64, 13
  %b4k  = shl i64 %b64, 12
  %b512 = shl i64 %b64, 9
  %q_full   = getelementptr inbounds float, ptr addrspace(1) %q_full_all, i64 %b8k
  %k_in     = getelementptr inbounds float, ptr addrspace(1) %k_in_all, i64 %b512
  %v_in     = getelementptr inbounds float, ptr addrspace(1) %v_in_all, i64 %b512
  %q_out    = getelementptr inbounds float, ptr addrspace(1) %q_out_all, i64 %b4k
  %q_out_h  = getelementptr inbounds half,  ptr addrspace(1) %q_out_all, i64 %b4k
  %gate_out = getelementptr inbounds float, ptr addrspace(1) %gate_out_all, i64 %b4k
  %is_q = icmp ult i32 %wg, 16
  br i1 %is_q, label %do_q, label %do_kv

do_q:
  %wg64 = zext i32 %wg to i64
  %q_src_off = shl i64 %wg64, 9 ; wg * 512
  %g_src_off = add i64 %q_src_off, 256
  %dst_off   = shl i64 %wg64, 8 ; wg * 256
  %p_qsrc    = getelementptr inbounds float, ptr addrspace(1) %q_full, i64 %q_src_off
  %p_gsrc    = getelementptr inbounds float, ptr addrspace(1) %q_full, i64 %g_src_off
  %p_qdst    = getelementptr inbounds float, ptr addrspace(1) %q_out, i64 %dst_off
  %p_qdst_h  = getelementptr inbounds half,  ptr addrspace(1) %q_out_h, i64 %dst_off
  %p_gdst    = getelementptr inbounds float, ptr addrspace(1) %gate_out, i64 %dst_off

  ; Copy gate + compute sum of squares over 256 dims (8 dims/lane: lane, lane+32, ..., lane+224)
  br label %q_ss_loop

q_ss_loop:
  %i  = phi i32 [ %lane, %do_q ], [ %i_next, %q_ss_body ]
  %ss = phi float [ 0.0, %do_q ], [ %ss_next, %q_ss_body ]
  %c  = icmp ult i32 %i, 256
  br i1 %c, label %q_ss_body, label %q_norm_rope

q_ss_body:
  %i64 = zext i32 %i to i64
  %pq  = getelementptr inbounds float, ptr addrspace(1) %p_qsrc, i64 %i64
  %pg  = getelementptr inbounds float, ptr addrspace(1) %p_gsrc, i64 %i64
  %pgd = getelementptr inbounds float, ptr addrspace(1) %p_gdst, i64 %i64
  %vq  = load float, ptr addrspace(1) %pq, align 4
  %vg  = load float, ptr addrspace(1) %pg, align 4
  store float %vg, ptr addrspace(1) %pgd, align 4
  %ss_next = call float @llvm.fma.f32(float %vq, float %vq, float %ss)
  %i_next  = add i32 %i, 32
  br label %q_ss_loop

q_norm_rope:
  %qtot = call float @w32_sum(float %ss)
  %qmn  = fmul float %qtot, 0x3F70000000000000 ; 1/256
  %qme  = fadd float %qmn, %eps
  %qsq  = call float @llvm.sqrt.f32(float %qme)
  %qinv0 = call float @llvm.amdgcn.rcp.f32(float %qsq)
  %qinv_s = fmul float %qinv0, 0x3FB7154760000000 ; 0.0625 * log2(e) for direct FP16 QSA 8W!
  %qinv  = select i1 %q_f16, float %qinv_s, float %qinv0

  ; Apply NeoX RoPE on pairs (lane, lane+32) for lane=0..31 (first 64 dims!)
  %l64   = zext i32 %lane to i64
  %l32   = add i64 %l64, 32
  %pq0   = getelementptr inbounds float, ptr addrspace(1) %p_qsrc, i64 %l64
  %pq1   = getelementptr inbounds float, ptr addrspace(1) %p_qsrc, i64 %l32
  %pw0   = getelementptr inbounds float, ptr addrspace(1) %q_norm, i64 %l64
  %pw1   = getelementptr inbounds float, ptr addrspace(1) %q_norm, i64 %l32
  %x0_0  = load float, ptr addrspace(1) %pq0, align 4
  %x1_0  = load float, ptr addrspace(1) %pq1, align 4
  %w0_0  = load float, ptr addrspace(1) %pw0, align 4
  %w1_0  = load float, ptr addrspace(1) %pw1, align 4
  %nx0   = fmul float %x0_0, %qinv
  %nx1   = fmul float %x1_0, %qinv
  %rx0   = fmul float %nx0, %w0_0
  %rx1   = fmul float %nx1, %w1_0

  ; freq = 10000000^(-2*lane/64) = exp(-lane * (ln(1e7) / 32))
  ; ln(1e7) = 16.11809565095832 -> / 32 = 0.5036904890924475
  %lf    = uitofp i32 %lane to float
  %exp_a = fmul float %lf, -0.5036904890924475
  %freq  = call float @fast_exp(float %exp_a)
  %posf  = uitofp i32 %rpos to float
  %ang   = fmul float %posf, %freq
  %ang_t = fmul float %ang, 0x3FC45F3060000000 ; 1 / (2 * pi)
  %ang_f = call float @llvm.floor.f32(float %ang_t)
  %ang_r = fsub float %ang_t, %ang_f ; [0, 1) safe for gfx1151 v_cos/v_sin at 1M+ ctx!
  %ca    = call float @llvm.amdgcn.cos.f32(float %ang_r)
  %sa    = call float @llvm.amdgcn.sin.f32(float %ang_r)

  %rq0_a = fmul float %rx0, %ca
  %rq0_b = fmul float %rx1, %sa
  %rq0   = fsub float %rq0_a, %rq0_b
  %rq1_a = fmul float %rx0, %sa
  %rq1   = call float @llvm.fma.f32(float %rx1, float %ca, float %rq1_a)

  br i1 %q_f16, label %qr_f16, label %qr_f32
qr_f16:
  %rq0h  = fptrunc float %rq0 to half
  %rq1h  = fptrunc float %rq1 to half
  %pd0h  = getelementptr inbounds half, ptr addrspace(1) %p_qdst_h, i64 %l64
  %pd1h  = getelementptr inbounds half, ptr addrspace(1) %p_qdst_h, i64 %l32
  store half %rq0h, ptr addrspace(1) %pd0h, align 2
  store half %rq1h, ptr addrspace(1) %pd1h, align 2
  br label %qr_j
qr_f32:
  %pd0   = getelementptr inbounds float, ptr addrspace(1) %p_qdst, i64 %l64
  %pd1   = getelementptr inbounds float, ptr addrspace(1) %p_qdst, i64 %l32
  store float %rq0, ptr addrspace(1) %pd0, align 4
  store float %rq1, ptr addrspace(1) %pd1, align 4
  br label %qr_j
qr_j:

  ; Remaining dims 64..255 (unrotated, just norm*w)
  %j0 = add i32 %lane, 64
  br label %q_tail

q_tail:
  %j  = phi i32 [ %j0, %qr_j ], [ %j_next, %q_tail_j ]
  %cj = icmp ult i32 %j, 256
  br i1 %cj, label %q_tail_body, label %exit

q_tail_body:
  %j64 = zext i32 %j to i64
  %pqs = getelementptr inbounds float, ptr addrspace(1) %p_qsrc, i64 %j64
  %pws = getelementptr inbounds float, ptr addrspace(1) %q_norm, i64 %j64
  %qv  = load float, ptr addrspace(1) %pqs, align 4
  %wv  = load float, ptr addrspace(1) %pws, align 4
  %qn  = fmul float %qv, %qinv
  %qo  = fmul float %qn, %wv
  br i1 %q_f16, label %qt_f16, label %qt_f32
qt_f16:
  %qoh  = fptrunc float %qo to half
  %pqdh = getelementptr inbounds half, ptr addrspace(1) %p_qdst_h, i64 %j64
  store half %qoh, ptr addrspace(1) %pqdh, align 2
  br label %q_tail_j
qt_f32:
  %pqd = getelementptr inbounds float, ptr addrspace(1) %p_qdst, i64 %j64
  store float %qo, ptr addrspace(1) %pqd, align 4
  br label %q_tail_j
q_tail_j:
  %j_next = add i32 %j, 32
  br label %q_tail

do_kv:
  %kv    = sub i32 %wg, 16
  %kv64  = zext i32 %kv to i64
  %kv256 = shl i64 %kv64, 8
  %pg_l  = lshr i32 %pos, 4
  %pg64  = zext i32 %pg_l to i64
  %ppg   = getelementptr inbounds i32, ptr addrspace(1) %page_table, i64 %pg64
  %phys  = load i32, ptr addrspace(1) %ppg, align 4
  %ph16  = shl i32 %phys, 4
  %tinp  = and i32 %pos, 15
  %pslot = or i32 %ph16, %tinp
  %pos64 = zext i32 %pslot to i64
  %p512  = shl i64 %pos64, 9
  %c_off = add i64 %p512, %kv256
  %sc_i0 = shl i64 %pos64, 1
  %sc_id = or i64 %sc_i0, %kv64
  %p_ksrc = getelementptr inbounds float, ptr addrspace(1) %k_in, i64 %kv256
  %p_vsrc = getelementptr inbounds float, ptr addrspace(1) %v_in, i64 %kv256
  call void @qsa_do_kv_write(ptr addrspace(1) %p_ksrc, ptr addrspace(1) %p_vsrc, ptr addrspace(1) %k_norm, ptr addrspace(1) %k_cache, ptr addrspace(1) %v_cache, ptr addrspace(1) %k_sc, ptr addrspace(1) %v_sc, i64 %c_off, i64 %sc_id, i32 %lane, i32 %rpos, float %eps)
  br label %exit

exit:
  ret void
}

; (qsa_gqa_attn_w32 unified into 8-head GQA shared-LDS kernel below!)

; ---------- 14. Parallel Wave32 Register-Only MoE Softmax(256) + Top-8 Selection ----------
; 50x FASTER than serial lane-0 loop!
; All 32 lanes hold 8 logits each in VGPRs (2 x global_load_b128 -> ZERO global mem reads in loop!).
; Parallel w32_max + w32_sum + 8 rounds of register max + ballot + cttz!
define amdgpu_kernel void @moe_topk8_route_w32(
    ptr addrspace(1) noalias readonly %logits256_all,
    ptr addrspace(1) noalias writeonly %out_ids8_all,
    ptr addrspace(1) noalias writeonly %out_w8_all) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x() ; 0..31
  %b    = call i32 @llvm.amdgcn.workgroup.id.x() ; 0..(B-1)
  %b64  = zext i32 %b to i64
  %b256 = shl i64 %b64, 8
  %b8   = shl i64 %b64, 3
  %logits256 = getelementptr inbounds float, ptr addrspace(1) %logits256_all, i64 %b256
  %out_ids8  = getelementptr inbounds i32,   ptr addrspace(1) %out_ids8_all,  i64 %b8
  %out_w8    = getelementptr inbounds float, ptr addrspace(1) %out_w8_all,    i64 %b8
  %l8   = shl i32 %lane, 3
  %l8_64 = zext i32 %l8 to i64
  %p0   = getelementptr inbounds float, ptr addrspace(1) %logits256, i64 %l8_64
  %p1   = getelementptr inbounds float, ptr addrspace(1) %p0, i64 4
  %v04  = load <4 x float>, ptr addrspace(1) %p0, align 16
  %v48  = load <4 x float>, ptr addrspace(1) %p1, align 16

  %x0 = extractelement <4 x float> %v04, i32 0
  %x1 = extractelement <4 x float> %v04, i32 1
  %x2 = extractelement <4 x float> %v04, i32 2
  %x3 = extractelement <4 x float> %v04, i32 3
  %x4 = extractelement <4 x float> %v48, i32 0
  %x5 = extractelement <4 x float> %v48, i32 1
  %x6 = extractelement <4 x float> %v48, i32 2
  %x7 = extractelement <4 x float> %v48, i32 3

  ; Parallel global max across all 256 logits
  %m01 = call float @llvm.maxnum.f32(float %x0, float %x1)
  %m23 = call float @llvm.maxnum.f32(float %x2, float %x3)
  %m45 = call float @llvm.maxnum.f32(float %x4, float %x5)
  %m67 = call float @llvm.maxnum.f32(float %x6, float %x7)
  %m03 = call float @llvm.maxnum.f32(float %m01, float %m23)
  %m47 = call float @llvm.maxnum.f32(float %m45, float %m67)
  %ml  = call float @llvm.maxnum.f32(float %m03, float %m47)
  %gmax = call float @w32_max(float %ml)

  ; Parallel softmax probabilities in VGPRs!
  %d0 = fsub float %x0, %gmax
  %e0 = call float @fast_exp(float %d0)
  %d1 = fsub float %x1, %gmax
  %e1 = call float @fast_exp(float %d1)
  %d2 = fsub float %x2, %gmax
  %e2 = call float @fast_exp(float %d2)
  %d3 = fsub float %x3, %gmax
  %e3 = call float @fast_exp(float %d3)
  %d4 = fsub float %x4, %gmax
  %e4 = call float @fast_exp(float %d4)
  %d5 = fsub float %x5, %gmax
  %e5 = call float @fast_exp(float %d5)
  %d6 = fsub float %x6, %gmax
  %e6 = call float @fast_exp(float %d6)
  %d7 = fsub float %x7, %gmax
  %e7 = call float @fast_exp(float %d7)

  %s01 = fadd float %e0, %e1
  %s23 = fadd float %e2, %e3
  %s45 = fadd float %e4, %e5
  %s67 = fadd float %e6, %e7
  %s03 = fadd float %s01, %s23
  %s47 = fadd float %s45, %s67
  %sl  = fadd float %s03, %s47
  %gsum = call float @w32_sum(float %sl)
  %inv_sum = call float @llvm.amdgcn.rcp.f32(float %gsum)

  %pr0 = fmul float %e0, %inv_sum
  %pr1 = fmul float %e1, %inv_sum
  %pr2 = fmul float %e2, %inv_sum
  %pr3 = fmul float %e3, %inv_sum
  %pr4 = fmul float %e4, %inv_sum
  %pr5 = fmul float %e5, %inv_sum
  %pr6 = fmul float %e6, %inv_sum
  %pr7 = fmul float %e7, %inv_sum
  br label %k_loop

k_loop:
  %k    = phi i32 [ 0, %entry ], [ %kn, %k_next ]
  %wsum = phi float [ 0.0, %entry ], [ %wsum2, %k_next ]
  %r0   = phi float [ %pr0, %entry ], [ %r0_n, %k_next ]
  %r1   = phi float [ %pr1, %entry ], [ %r1_n, %k_next ]
  %r2   = phi float [ %pr2, %entry ], [ %r2_n, %k_next ]
  %r3   = phi float [ %pr3, %entry ], [ %r3_n, %k_next ]
  %r4   = phi float [ %pr4, %entry ], [ %r4_n, %k_next ]
  %r5   = phi float [ %pr5, %entry ], [ %r5_n, %k_next ]
  %r6   = phi float [ %pr6, %entry ], [ %r6_n, %k_next ]
  %r7   = phi float [ %pr7, %entry ], [ %r7_n, %k_next ]
  %ck   = icmp ult i32 %k, 8
  br i1 %ck, label %k_body, label %renorm

k_body:
  ; Local argmax across this lane's 8 VGPRs
  %c1 = fcmp ogt float %r1, %r0
  %bv1 = select i1 %c1, float %r1, float %r0
  %bi1 = select i1 %c1, i32 1, i32 0
  %c2 = fcmp ogt float %r2, %bv1
  %bv2 = select i1 %c2, float %r2, float %bv1
  %bi2 = select i1 %c2, i32 2, i32 %bi1
  %c3 = fcmp ogt float %r3, %bv2
  %bv3 = select i1 %c3, float %r3, float %bv2
  %bi3 = select i1 %c3, i32 3, i32 %bi2
  %c4 = fcmp ogt float %r4, %bv3
  %bv4 = select i1 %c4, float %r4, float %bv3
  %bi4 = select i1 %c4, i32 4, i32 %bi3
  %c5 = fcmp ogt float %r5, %bv4
  %bv5 = select i1 %c5, float %r5, float %bv4
  %bi5 = select i1 %c5, i32 5, i32 %bi4
  %c6 = fcmp ogt float %r6, %bv5
  %bv6 = select i1 %c6, float %r6, float %bv5
  %bi6 = select i1 %c6, i32 6, i32 %bi5
  %c7 = fcmp ogt float %r7, %bv6
  %bv7 = select i1 %c7, float %r7, float %bv6
  %bi7 = select i1 %c7, i32 7, i32 %bi6

  %wmax = call float @w32_max(float %bv7)
  %is_eq = fcmp oeq float %bv7, %wmax
  %mask  = call i32 @llvm.amdgcn.ballot.i32(i1 %is_eq)
  %win_lane = call i32 @llvm.cttz.i32(i32 %mask, i1 true)
  %i_win = icmp eq i32 %lane, %win_lane
  br i1 %i_win, label %wr_win, label %k_next

wr_win:
  %win_id = add i32 %l8, %bi7
  %k64    = zext i32 %k to i64
  %pid    = getelementptr inbounds i32, ptr addrspace(1) %out_ids8, i64 %k64
  %pw     = getelementptr inbounds float, ptr addrspace(1) %out_w8, i64 %k64
  store i32 %win_id, ptr addrspace(1) %pid, align 4
  store float %wmax, ptr addrspace(1) %pw, align 4
  br label %k_next

k_next:
  ; Clear winning VGPR on winning lane only
  %eq0 = icmp eq i32 %bi7, 0
  %cl0 = and i1 %i_win, %eq0
  %r0_n = select i1 %cl0, float -1.0, float %r0
  %eq1 = icmp eq i32 %bi7, 1
  %cl1 = and i1 %i_win, %eq1
  %r1_n = select i1 %cl1, float -1.0, float %r1
  %eq2 = icmp eq i32 %bi7, 2
  %cl2 = and i1 %i_win, %eq2
  %r2_n = select i1 %cl2, float -1.0, float %r2
  %eq3 = icmp eq i32 %bi7, 3
  %cl3 = and i1 %i_win, %eq3
  %r3_n = select i1 %cl3, float -1.0, float %r3
  %eq4 = icmp eq i32 %bi7, 4
  %cl4 = and i1 %i_win, %eq4
  %r4_n = select i1 %cl4, float -1.0, float %r4
  %eq5 = icmp eq i32 %bi7, 5
  %cl5 = and i1 %i_win, %eq5
  %r5_n = select i1 %cl5, float -1.0, float %r5
  %eq6 = icmp eq i32 %bi7, 6
  %cl6 = and i1 %i_win, %eq6
  %r6_n = select i1 %cl6, float -1.0, float %r6
  %eq7 = icmp eq i32 %bi7, 7
  %cl7 = and i1 %i_win, %eq7
  %r7_n = select i1 %cl7, float -1.0, float %r7

  %wsum2 = fadd float %wsum, %wmax
  %kn    = add i32 %k, 1
  br label %k_loop

renorm:
  %is_l8 = icmp ult i32 %lane, 8
  br i1 %is_l8, label %rn_wr, label %exit

rn_wr:
  %inv_w = call float @llvm.amdgcn.rcp.f32(float %wsum)
  %l64   = zext i32 %lane to i64
  %pr    = getelementptr inbounds float, ptr addrspace(1) %out_w8, i64 %l64
  %vr    = load float, ptr addrspace(1) %pr, align 4
  %vn    = fmul float %vr, %inv_w
  store float %vn, ptr addrspace(1) %pr, align 4
  br label %exit

exit:
  ret void
}

; ---------- 15. SwiGLU: out[i] = silu(gate[i]) * up[i] (for N = 4096 or 512) ----------
; (vec_swiglu_w32 merged into unified kernel)

; ---------- 16. Reduce 8 MoE Experts + Gated Shared Expert -> ffn_out[2048] ----------
; Grid: 2048 threads (WG=256)
; (moe_reduce_shexp_w32 merged into unified kernel)


; ---------- 18. Batched Fused HC Up + Sigmoid + Mean Mix (B in 1..8) ----------
; Reads w_up_q8 [8192, 256] ONCE from VRAM for all B tokens!
; lo_batch: [B, 264] (stride 264 floats!), xn_batch: [B, 8192], mixed_batch: [B, 2048]
define internal float @q8_dot256_deq(<4 x float> %q0f, <4 x float> %q1f, float %df, ptr addrspace(1) %lo_ptr, i64 %l8_64) alwaysinline {
  %px0 = getelementptr inbounds float, ptr addrspace(1) %lo_ptr, i64 %l8_64
  %px1 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 4
  %x0  = load <4 x float>, ptr addrspace(1) %px0, align 16
  %x1  = load <4 x float>, ptr addrspace(1) %px1, align 16
  %m0  = fmul <4 x float> %q0f, %x0
  %m1  = fmul <4 x float> %q1f, %x1
  %ms  = fadd <4 x float> %m0, %m1
  %e0  = extractelement <4 x float> %ms, i32 0
  %e1  = extractelement <4 x float> %ms, i32 1
  %e2  = extractelement <4 x float> %ms, i32 2
  %e3  = extractelement <4 x float> %ms, i32 3
  %s01 = fadd float %e0, %e1
  %s23 = fadd float %e2, %e3
  %sl  = fadd float %s01, %s23
  %sc  = fmul float %df, %sl
  %tot = call float @w32_sum(float %sc)
  ret float %tot
}


; ---------- 19. Batched F32 GEMM (B in 1..8) for MoE Router ----------
define internal float @f32_dot4(<4 x float> %w, ptr addrspace(1) %px) alwaysinline {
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

; (gemm_f32_batch_w32 merged into unified kernel)

; ---------- 20. Wide-K FP16 GEMV (for lossless FP16 MoE Routers: 2x less router bandwidth!) ----------
; Grid: N * 128 (4 waves/row), WG=128
; (gemv_f16_wide_w32 merged into unified kernel)

; ---------- 21. Batched FP16 GEMM (B in 1..8) for FP16 MoE Routers ----------
define amdgpu_kernel void @gemm_f16_batch_w32(
    ptr addrspace(1) noalias readonly %w_f16,
    ptr addrspace(1) noalias readonly %x_batch,
    ptr addrspace(1) noalias writeonly %y_batch,
    i32 %N_fl,
    i32 %K,
    i32 %B) #0 {
entry:
  %is_f32 = icmp slt i32 %N_fl, 0
  %N    = and i32 %N_fl, 2147483647
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %row0 = shl i32 %gid, 2
  %row  = add i32 %row0, %wave
  %ok   = icmp ult i32 %row, %N
  br i1 %ok, label %setup, label %exit

setup:
  %row64 = zext i32 %row to i64
  %K64   = zext i32 %K to i64
  %roff  = mul i64 %row64, %K64
  %w_rh  = getelementptr inbounds half,  ptr addrspace(1) %w_f16, i64 %roff
  %w_rf  = getelementptr inbounds float, ptr addrspace(1) %w_f16, i64 %roff
  %w_row = select i1 %is_f32, ptr addrspace(1) %w_rf, ptr addrspace(1) %w_rh
  %k0    = shl i32 %lane, 2

  %Bm1 = sub i32 %B, 1
  %c1  = icmp ult i32 1, %B
  %b1i = select i1 %c1, i32 1, i32 %Bm1
  %c2  = icmp ult i32 2, %B
  %b2i = select i1 %c2, i32 2, i32 %Bm1
  %c3  = icmp ult i32 3, %B
  %b3i = select i1 %c3, i32 3, i32 %Bm1
  %c4  = icmp ult i32 4, %B
  %b4i = select i1 %c4, i32 4, i32 %Bm1
  %c5  = icmp ult i32 5, %B
  %b5i = select i1 %c5, i32 5, i32 %Bm1
  %c6  = icmp ult i32 6, %B
  %b6i = select i1 %c6, i32 6, i32 %Bm1
  %c7  = icmp ult i32 7, %B
  %b7i = select i1 %c7, i32 7, i32 %Bm1

  %b1_64 = zext i32 %b1i to i64
  %o1 = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds float, ptr addrspace(1) %x_batch, i64 %o1
  %b2_64 = zext i32 %b2i to i64
  %o2 = mul i64 %b2_64, %K64
  %x2_base = getelementptr inbounds float, ptr addrspace(1) %x_batch, i64 %o2
  %b3_64 = zext i32 %b3i to i64
  %o3 = mul i64 %b3_64, %K64
  %x3_base = getelementptr inbounds float, ptr addrspace(1) %x_batch, i64 %o3
  %b4_64 = zext i32 %b4i to i64
  %o4 = mul i64 %b4_64, %K64
  %x4_base = getelementptr inbounds float, ptr addrspace(1) %x_batch, i64 %o4
  %b5_64 = zext i32 %b5i to i64
  %o5 = mul i64 %b5_64, %K64
  %x5_base = getelementptr inbounds float, ptr addrspace(1) %x_batch, i64 %o5
  %b6_64 = zext i32 %b6i to i64
  %o6 = mul i64 %b6_64, %K64
  %x6_base = getelementptr inbounds float, ptr addrspace(1) %x_batch, i64 %o6
  %b7_64 = zext i32 %b7i to i64
  %o7 = mul i64 %b7_64, %K64
  %x7_base = getelementptr inbounds float, ptr addrspace(1) %x_batch, i64 %o7
  br label %loop

loop:
  %k  = phi i32 [ %k0, %setup ], [ %k_next, %body_ok ]
  %a0 = phi float [ 0.0, %setup ], [ %a0_n, %body_ok ]
  %a1 = phi float [ 0.0, %setup ], [ %a1_n, %body_ok ]
  %a2 = phi float [ 0.0, %setup ], [ %a2_n, %body_ok ]
  %a3 = phi float [ 0.0, %setup ], [ %a3_n, %body_ok ]
  %a4 = phi float [ 0.0, %setup ], [ %a4_n, %body_ok ]
  %a5 = phi float [ 0.0, %setup ], [ %a5_n, %body_ok ]
  %a6 = phi float [ 0.0, %setup ], [ %a6_n, %body_ok ]
  %a7 = phi float [ 0.0, %setup ], [ %a7_n, %body_ok ]
  %c  = icmp ult i32 %k, %K
  br i1 %c, label %body, label %reduce

body:
  %k64 = zext i32 %k to i64
  br i1 %is_f32, label %ld_wf, label %ld_wh
ld_wf:
  %pwf = getelementptr inbounds float, ptr addrspace(1) %w_row, i64 %k64
  %wvf = load <4 x float>, ptr addrspace(1) %pwf, align 16
  br label %body_ok
ld_wh:
  %pw  = getelementptr inbounds half, ptr addrspace(1) %w_row, i64 %k64
  %wh  = load <4 x half>, ptr addrspace(1) %pw, align 8
  %wvh = fpext <4 x half> %wh to <4 x float>
  br label %body_ok
body_ok:
  %wv  = phi <4 x float> [ %wvf, %ld_wf ], [ %wvh, %ld_wh ]

  %px0 = getelementptr inbounds float, ptr addrspace(1) %x_batch, i64 %k64
  %d0  = call float @f32_dot4(<4 x float> %wv, ptr addrspace(1) %px0)
  %a0_n = fadd float %a0, %d0
  %px1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %k64
  %d1  = call float @f32_dot4(<4 x float> %wv, ptr addrspace(1) %px1)
  %a1_n = fadd float %a1, %d1
  %px2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %k64
  %d2  = call float @f32_dot4(<4 x float> %wv, ptr addrspace(1) %px2)
  %a2_n = fadd float %a2, %d2
  %px3 = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %k64
  %d3  = call float @f32_dot4(<4 x float> %wv, ptr addrspace(1) %px3)
  %a3_n = fadd float %a3, %d3
  %px4 = getelementptr inbounds float, ptr addrspace(1) %x4_base, i64 %k64
  %d4  = call float @f32_dot4(<4 x float> %wv, ptr addrspace(1) %px4)
  %a4_n = fadd float %a4, %d4
  %px5 = getelementptr inbounds float, ptr addrspace(1) %x5_base, i64 %k64
  %d5  = call float @f32_dot4(<4 x float> %wv, ptr addrspace(1) %px5)
  %a5_n = fadd float %a5, %d5
  %px6 = getelementptr inbounds float, ptr addrspace(1) %x6_base, i64 %k64
  %d6  = call float @f32_dot4(<4 x float> %wv, ptr addrspace(1) %px6)
  %a6_n = fadd float %a6, %d6
  %px7 = getelementptr inbounds float, ptr addrspace(1) %x7_base, i64 %k64
  %d7  = call float @f32_dot4(<4 x float> %wv, ptr addrspace(1) %px7)
  %a7_n = fadd float %a7, %d7

  %k_next = add i32 %k, 128
  br label %loop

reduce:
  %t0 = call float @w32_sum(float %a0)
  %t1 = call float @w32_sum(float %a1)
  %t2 = call float @w32_sum(float %a2)
  %t3 = call float @w32_sum(float %a3)
  %t4 = call float @w32_sum(float %a4)
  %t5 = call float @w32_sum(float %a5)
  %t6 = call float @w32_sum(float %a6)
  %t7 = call float @w32_sum(float %a7)
  %l0 = icmp eq i32 %lane, 0
  br i1 %l0, label %wr0, label %exit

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


; ---------- 24. GPU-Side Argmax over 248,320 Vocab (ZERO 1-8 MB D2H Logits Copy!) ----------
; Stage 1: Grid = (B * 256) * 256 threads (256 WGs per batch item, WG=256).
; Writes 256 (max_val, max_idx) pairs per batch item into scratch.
@lds_am_v = internal addrspace(3) global [8 x float] undef, align 16
@lds_am_i = internal addrspace(3) global [8 x i32]   undef, align 16

define amdgpu_kernel void @argmax_vocab_stage1_w32(
    ptr addrspace(1) noalias readonly %logits_batch,
    ptr addrspace(1) noalias writeonly %part_vals, ; [B, 256]
    ptr addrspace(1) noalias writeonly %part_idxs, ; [B, 256]
    i32 %V) #2 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x() ; 0..255
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %b     = lshr i32 %gid, 8  ; gid / 256
  %wg    = and i32 %gid, 255 ; 0..255
  %wave  = lshr i32 %tid, 5  ; 0..7
  %lane  = and i32 %tid, 31
  %b64   = zext i32 %b to i64
  %V64   = zext i32 %V to i64
  %boff  = mul i64 %b64, %V64
  %lrow  = getelementptr inbounds float, ptr addrspace(1) %logits_batch, i64 %boff
  %wg256 = shl i32 %wg, 8
  %i0    = add i32 %wg256, %tid
  br label %loop

loop:
  %i  = phi i32 [ %i0, %entry ], [ %i_n, %body ]
  %mv = phi float [ 0xFFF0000000000000, %entry ], [ %mv_n, %body ]
  %mi = phi i32 [ 0, %entry ], [ %mi_n, %body ]
  %c  = icmp ult i32 %i, %V
  br i1 %c, label %body, label %reduce

body:
  %i64  = zext i32 %i to i64
  %pl   = getelementptr inbounds float, ptr addrspace(1) %lrow, i64 %i64
  %val  = load float, ptr addrspace(1) %pl, align 4
  %gt   = fcmp ogt float %val, %mv
  %mv_n = select i1 %gt, float %val, float %mv
  %mi_n = select i1 %gt, i32 %i, i32 %mi
  %i_n  = add i32 %i, 65536 ; 256 WGs * 256 threads
  br label %loop

reduce:
  %wmax = call float @w32_max(float %mv)
  %eq   = fcmp oeq float %mv, %wmax
  %msk  = call i32 @llvm.amdgcn.ballot.i32(i1 %eq)
  %wl   = call i32 @llvm.cttz.i32(i32 %msk, i1 true)
  %win  = icmp eq i32 %lane, %wl
  br i1 %win, label %wr_lds, label %sync_lds

wr_lds:
  %pv = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 %wave
  %pi = getelementptr inbounds [8 x i32],   ptr addrspace(3) @lds_am_i, i32 0, i32 %wave
  store float %mv, ptr addrspace(3) %pv, align 4
  store i32   %mi, ptr addrspace(3) %pi, align 4
  br label %sync_lds

sync_lds:
  call void @wg_barrier()
  %is_t0 = icmp eq i32 %tid, 0
  br i1 %is_t0, label %fin, label %exit

fin:
  br label %floop

floop:
  %w   = phi i32 [ 0, %fin ], [ %w_n, %fbody ]
  %bmv = phi float [ 0xFFF0000000000000, %fin ], [ %bmv_n, %fbody ]
  %bmi = phi i32 [ 0, %fin ], [ %bmi_n, %fbody ]
  %cw  = icmp ult i32 %w, 8
  br i1 %cw, label %fbody, label %fwr

fbody:
  %fpv = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 %w
  %fpi = getelementptr inbounds [8 x i32],   ptr addrspace(3) @lds_am_i, i32 0, i32 %w
  %fv  = load float, ptr addrspace(3) %fpv, align 4
  %fi  = load i32,   ptr addrspace(3) %fpi, align 4
  %fgt = fcmp ogt float %fv, %bmv
  %bmv_n = select i1 %fgt, float %fv, float %bmv
  %bmi_n = select i1 %fgt, i32 %fi, i32 %bmi
  %w_n   = add i32 %w, 1
  br label %floop

fwr:
  %gid64 = zext i32 %gid to i64
  %opv = getelementptr inbounds float, ptr addrspace(1) %part_vals, i64 %gid64
  %opi = getelementptr inbounds i32,   ptr addrspace(1) %part_idxs, i64 %gid64
  store float %bmv, ptr addrspace(1) %opv, align 4
  store i32   %bmi, ptr addrspace(1) %opi, align 4
  br label %exit

exit:
  ret void
}

; Stage 2: Grid = B * 256 threads (1 WG per batch item) -> writes out_ids[b]!
define amdgpu_kernel void @argmax_vocab_stage2_w32(
    ptr addrspace(1) noalias readonly %part_vals,
    ptr addrspace(1) noalias readonly %part_idxs,
    ptr addrspace(1) noalias writeonly %out_ids) #2 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x() ; 0..255
  %b     = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %b64   = zext i32 %b to i64
  %b256  = shl i64 %b64, 8
  %tid64 = zext i32 %tid to i64
  %idx   = add i64 %b256, %tid64
  %pv    = getelementptr inbounds float, ptr addrspace(1) %part_vals, i64 %idx
  %pi    = getelementptr inbounds i32,   ptr addrspace(1) %part_idxs, i64 %idx
  %mv    = load float, ptr addrspace(1) %pv, align 4
  %mi    = load i32,   ptr addrspace(1) %pi, align 4

  %wmax = call float @w32_max(float %mv)
  %eq   = fcmp oeq float %mv, %wmax
  %msk  = call i32 @llvm.amdgcn.ballot.i32(i1 %eq)
  %wl   = call i32 @llvm.cttz.i32(i32 %msk, i1 true)
  %win  = icmp eq i32 %lane, %wl
  br i1 %win, label %wr_lds, label %sync_lds

wr_lds:
  %lpv = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 %wave
  %lpi = getelementptr inbounds [8 x i32],   ptr addrspace(3) @lds_am_i, i32 0, i32 %wave
  store float %mv, ptr addrspace(3) %lpv, align 4
  store i32   %mi, ptr addrspace(3) %lpi, align 4
  br label %sync_lds

sync_lds:
  call void @wg_barrier()
  %is_t0 = icmp eq i32 %tid, 0
  br i1 %is_t0, label %fin, label %exit

fin:
  br label %floop

floop:
  %w   = phi i32 [ 0, %fin ], [ %w_n, %fbody ]
  %bmv = phi float [ 0xFFF0000000000000, %fin ], [ %bmv_n, %fbody ]
  %bmi = phi i32 [ 0, %fin ], [ %bmi_n, %fbody ]
  %cw  = icmp ult i32 %w, 8
  br i1 %cw, label %fbody, label %fwr

fbody:
  %fpv = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 %w
  %fpi = getelementptr inbounds [8 x i32],   ptr addrspace(3) @lds_am_i, i32 0, i32 %w
  %fv  = load float, ptr addrspace(3) %fpv, align 4
  %fi  = load i32,   ptr addrspace(3) %fpi, align 4
  %fgt = fcmp ogt float %fv, %bmv
  %bmv_n = select i1 %fgt, float %fv, float %bmv
  %bmi_n = select i1 %fgt, i32 %fi, i32 %bmi
  %w_n   = add i32 %w, 1
  br label %floop

fwr:
  %po = getelementptr inbounds i32, ptr addrspace(1) %out_ids, i64 %b64
  store i32 %bmi, ptr addrspace(1) %po, align 4
  br label %exit

exit:
  ret void
}

; ---------- 25. Exp M1: O(1)-LDS Cross-Batch MoE Expert Deduplication (B in 1..32, 0 inner global loads!) ----------
; Input:  exp_ids_all [B, 8] (int32), B in 1..32
; Output: uniq_eids [256] (int32), tok_masks [256] (uint32 bitmask of tokens b=0..31),
;         slot_map [256, 32] (int32 slot s=0..7 for each (u, b)), n_uniq [1] (uint32)
@lds_moe_map = internal addrspace(3) global [256 x i32] undef, align 16
@lds_moe_msk = internal addrspace(3) global [256 x i32] undef, align 16

define amdgpu_kernel void @moe_group_batch_w32(
    ptr addrspace(1) noalias readonly %exp_ids_all,
    ptr addrspace(1) noalias %uniq_eids,
    ptr addrspace(1) noalias %tok_masks,
    ptr addrspace(1) noalias %slot_map,
    ptr addrspace(1) noalias writeonly %n_uniq_out,
    i32 %B) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  br label %clr_loop

clr_loop:
  %c = phi i32 [ %lane, %entry ], [ %c_n, %clr_body ]
  %cc = icmp ult i32 %c, 256
  br i1 %cc, label %clr_body, label %clr_done

clr_body:
  %pm = getelementptr inbounds [256 x i32], ptr addrspace(3) @lds_moe_map, i32 0, i32 %c
  store i32 -1, ptr addrspace(3) %pm, align 4
  %c_n = add i32 %c, 32
  br label %clr_loop

clr_done:
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %work, label %exit

work:
  %tot = shl i32 %B, 3 ; B * 8
  br label %iloop

iloop:
  %i = phi i32 [ 0, %work ], [ %i_n, %inext ]
  %u = phi i32 [ 0, %work ], [ %u_n, %inext ]
  %ci = icmp ult i32 %i, %tot
  br i1 %ci, label %ibody, label %wr_init

ibody:
  %i64  = zext i32 %i to i64
  %pe   = getelementptr inbounds i32, ptr addrspace(1) %exp_ids_all, i64 %i64
  %eid  = load i32, ptr addrspace(1) %pe, align 4
  %b    = lshr i32 %i, 3
  %sl   = and i32 %i, 7
  %bbit = shl i32 1, %b
  %pmap = getelementptr inbounds [256 x i32], ptr addrspace(3) @lds_moe_map, i32 0, i32 %eid
  %k    = load i32, ptr addrspace(3) %pmap, align 4
  %hit  = icmp sge i32 %k, 0
  br i1 %hit, label %found, label %add_new

found:
  %plm  = getelementptr inbounds [256 x i32], ptr addrspace(3) @lds_moe_msk, i32 0, i32 %k
  %om   = load i32, ptr addrspace(3) %plm, align 4
  %nm   = or i32 %om, %bbit
  store i32 %nm, ptr addrspace(3) %plm, align 4
  %k64  = zext i32 %k to i64
  %k8   = shl i64 %k64, 5
  %b64f = zext i32 %b to i64
  %smf  = add i64 %k8, %b64f
  %psf  = getelementptr inbounds i32, ptr addrspace(1) %slot_map, i64 %smf
  store i32 %sl, ptr addrspace(1) %psf, align 4
  br label %inext

add_new:
  store i32 %u, ptr addrspace(3) %pmap, align 4
  %plmn = getelementptr inbounds [256 x i32], ptr addrspace(3) @lds_moe_msk, i32 0, i32 %u
  store i32 %bbit, ptr addrspace(3) %plmn, align 4
  %u64  = zext i32 %u to i64
  %pnu  = getelementptr inbounds i32, ptr addrspace(1) %uniq_eids, i64 %u64
  store i32 %eid, ptr addrspace(1) %pnu, align 4
  %u8   = shl i64 %u64, 5
  %b64n = zext i32 %b to i64
  %smn  = add i64 %u8, %b64n
  %psn  = getelementptr inbounds i32, ptr addrspace(1) %slot_map, i64 %smn
  store i32 %sl, ptr addrspace(1) %psn, align 4
  %u_inc = add i32 %u, 1
  br label %inext

inext:
  %u_n = phi i32 [ %u, %found ], [ %u_inc, %add_new ]
  %i_n = add i32 %i, 1
  br label %iloop

wr_init:
  store i32 %u, ptr addrspace(1) %n_uniq_out, align 4
  br label %wr_loop

wr_loop:
  %w  = phi i32 [ 0, %wr_init ], [ %w_n, %wr_body ]
  %cw = icmp ult i32 %w, %u
  br i1 %cw, label %wr_body, label %exit

wr_body:
  %pwl = getelementptr inbounds [256 x i32], ptr addrspace(3) @lds_moe_msk, i32 0, i32 %w
  %mv  = load i32, ptr addrspace(3) %pwl, align 4
  %w64 = zext i32 %w to i64
  %pwg = getelementptr inbounds i32, ptr addrspace(1) %tok_masks, i64 %w64
  store i32 %mv, ptr addrspace(1) %pwg, align 4
  %w_n = add i32 %w, 1
  br label %wr_loop

exit:
  ret void
}


; ============================================================================
; Stage 1: 100%-GPU Zero-Sync DFlash2 Kernels (Eliminates CPU SWA & 31 Syncs!)
; ============================================================================

; ---------- 27. DFlash2 Batched RMSNorm(D=2048): Grid = B * 128, WG = 128 ----------
define amdgpu_kernel void @df_rmsnorm_batch_w32(
    ptr addrspace(1) noalias readonly %x_batch,
    ptr addrspace(1) noalias readonly %w_norm,
    ptr addrspace(1) noalias writeonly %y_batch,
    i32 %D,
    float %eps) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x() ; 0..127
  %b    = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %b64  = zext i32 %b to i64
  %D64  = zext i32 %D to i64
  %boff = mul i64 %b64, %D64
  %xr   = getelementptr inbounds float, ptr addrspace(1) %x_batch, i64 %boff
  %yr   = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %boff
  %i0   = shl i32 %tid, 2
  br label %ss_loop

ss_loop:
  %i  = phi i32 [ %i0, %entry ], [ %i_n, %ss_body ]
  %ss = phi float [ 0.0, %entry ], [ %ss_n, %ss_body ]
  %c  = icmp ult i32 %i, %D
  br i1 %c, label %ss_body, label %reduce

ss_body:
  %i64 = zext i32 %i to i64
  %px  = getelementptr inbounds float, ptr addrspace(1) %xr, i64 %i64
  %v   = load <4 x float>, ptr addrspace(1) %px, align 16
  %v2  = fmul <4 x float> %v, %v
  %e0  = extractelement <4 x float> %v2, i32 0
  %e1  = extractelement <4 x float> %v2, i32 1
  %e2  = extractelement <4 x float> %v2, i32 2
  %e3  = extractelement <4 x float> %v2, i32 3
  %s01 = fadd float %e0, %e1
  %s23 = fadd float %e2, %e3
  %st  = fadd float %s01, %s23
  %ss_n = fadd float %ss, %st
  %i_n  = add i32 %i, 512
  br label %ss_loop

reduce:
  %ws  = call float @w32_sum(float %ss)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %wr_lds, label %sync_lds

wr_lds:
  %pl = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 %wave
  store float %ws, ptr addrspace(3) %pl, align 4
  br label %sync_lds

sync_lds:
  call void @wg_barrier()
  %p0 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 0
  %p1 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 1
  %p2 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 2
  %p3 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 3
  %v0 = load float, ptr addrspace(3) %p0, align 4
  %v1 = load float, ptr addrspace(3) %p1, align 4
  %v2l = load float, ptr addrspace(3) %p2, align 4
  %v3 = load float, ptr addrspace(3) %p3, align 4
  %t01 = fadd float %v0, %v1
  %t23 = fadd float %v2l, %v3
  %tot = fadd float %t01, %t23
  %Df  = uitofp i32 %D to float
  %mn  = fdiv float %tot, %Df
  %me  = fadd float %mn, %eps
  %sq  = call float @llvm.sqrt.f32(float %me)
  %inv = call float @llvm.amdgcn.rcp.f32(float %sq)
  %iv0 = insertelement <4 x float> undef, float %inv, i32 0
  %ivv = shufflevector <4 x float> %iv0, <4 x float> undef, <4 x i32> zeroinitializer
  br label %wr_loop

wr_loop:
  %j  = phi i32 [ %i0, %sync_lds ], [ %j_n, %wr_body ]
  %cj = icmp ult i32 %j, %D
  br i1 %cj, label %wr_body, label %exit

wr_body:
  %j64 = zext i32 %j to i64
  %px2 = getelementptr inbounds float, ptr addrspace(1) %xr, i64 %j64
  %pw2 = getelementptr inbounds float, ptr addrspace(1) %w_norm, i64 %j64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %yr, i64 %j64
  %xv  = load <4 x float>, ptr addrspace(1) %px2, align 16
  %wv  = load <4 x float>, ptr addrspace(1) %pw2, align 16
  %nv  = fmul <4 x float> %xv, %ivv
  %ov  = fmul <4 x float> %nv, %wv
  store <4 x float> %ov, ptr addrspace(1) %py2, align 16
  %j_n = add i32 %j, 512
  br label %wr_loop

exit:
  ret void
}

; ---------- 28. DFlash2 Dynamic Conv2 + Optional Residual Add ----------
; Grid: B * 2048, WG: 128. mode=0 -> write out; mode=1 -> resid += acc.
define amdgpu_kernel void @df_conv2_batch_w32(
    ptr addrspace(1) noalias readonly %hidden, ; [B, 2048]
    ptr addrspace(1) noalias readonly %dyn,    ; [B, 512]
    ptr addrspace(1) noalias readonly %base,   ; [2, 2, 2048]
    ptr addrspace(1) %out,                     ; [B, 2048] (output if mode==0, or resid if mode==1)
    i32 %side,
    i32 %mode) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %g128 = shl i32 %gid, 7
  %idx = add i32 %g128, %tid
  %b   = lshr i32 %idx, 11
  %i   = and i32 %idx, 2047
  %grp = lshr i32 %i, 4

  %b512  = shl i32 %b, 9
  %s256  = shl i32 %side, 8
  %dbase = add i32 %b512, %s256
  %d0i   = add i32 %dbase, %grp
  %d0_64 = zext i32 %d0i to i64
  %pd0   = getelementptr inbounds float, ptr addrspace(1) %dyn, i64 %d0_64
  %d0    = load float, ptr addrspace(1) %pd0, align 4

  %s4096 = shl i32 %side, 12
  %b0i   = add i32 %s4096, %i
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
  %d1i   = add i32 %d0i, 128
  %d1_64 = zext i32 %d1i to i64
  %pd1   = getelementptr inbounds float, ptr addrspace(1) %dyn, i64 %d1_64
  %d1    = load float, ptr addrspace(1) %pd1, align 4
  %b1_64 = add i64 %b0_64, 2048
  %pb1   = getelementptr inbounds float, ptr addrspace(1) %base, i64 %b1_64
  %bv1   = load float, ptr addrspace(1) %pb1, align 4
  %w1    = fadd float %d1, %bv1
  %pidx  = sub i64 %idx64, 2048
  %ph1   = getelementptr inbounds float, ptr addrspace(1) %hidden, i64 %pidx
  %hv1   = load float, ptr addrspace(1) %ph1, align 4
  %acc1  = call float @llvm.fma.f32(float %w1, float %hv1, float %acc0)
  br label %store_res

store_res:
  %acc   = phi float [ %acc0, %entry ], [ %acc1, %add_prev ]
  %po    = getelementptr inbounds float, ptr addrspace(1) %out, i64 %idx64
  %is_add = icmp ne i32 %mode, 0
  br i1 %is_add, label %do_add, label %do_wr

do_add:
  %old = load float, ptr addrspace(1) %po, align 4
  %nw  = fadd float %old, %acc
  store float %nw, ptr addrspace(1) %po, align 4
  ret void

do_wr:
  store float %acc, ptr addrspace(1) %po, align 4
  ret void
}

; ---------- 29. DFlash2 QK RMSNorm(128) + NeoX RoPE(base=1e7) In-Place ----------
; Grid: (B * 18) * 32, WG: 32 (1 Wave32 per (b, head): h=0..15 Q, h=16..17 K)
define amdgpu_kernel void @df_qknorm_rope_batch_w32(
    ptr addrspace(1) %q_blk,                  ; [B, 16, 128]
    ptr addrspace(1) %k_blk,                  ; [B, 2, 128]
    ptr addrspace(1) noalias readonly %q_norm,; [128]
    ptr addrspace(1) noalias readonly %k_norm,; [128]
    i32 %anchor_pos) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x() ; 0..31
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %b    = udiv i32 %gid, 18
  %h    = urem i32 %gid, 18
  %pos  = add i32 %anchor_pos, %b
  %is_q = icmp ult i32 %h, 16

  %b64  = zext i32 %b to i64
  %h64  = zext i32 %h to i64
  %qb   = shl i64 %b64, 11 ; b * 2048
  %qh   = shl i64 %h64, 7  ; h * 128
  %qo   = add i64 %qb, %qh
  %pq   = getelementptr inbounds float, ptr addrspace(1) %q_blk, i64 %qo

  %kh_i = sub i32 %h, 16
  %kh64 = zext i32 %kh_i to i64
  %kb   = shl i64 %b64, 8  ; b * 256
  %kh   = shl i64 %kh64, 7 ; kh * 128
  %ko   = add i64 %kb, %kh
  %pk   = getelementptr inbounds float, ptr addrspace(1) %k_blk, i64 %ko

  %vec  = select i1 %is_q, ptr addrspace(1) %pq, ptr addrspace(1) %pk
  %wn   = select i1 %is_q, ptr addrspace(1) %q_norm, ptr addrspace(1) %k_norm

  %j0   = zext i32 %lane to i64
  %j1   = add i64 %j0, 32
  %j2   = add i64 %j0, 64
  %j3   = add i64 %j0, 96

  %p0 = getelementptr inbounds float, ptr addrspace(1) %vec, i64 %j0
  %p1 = getelementptr inbounds float, ptr addrspace(1) %vec, i64 %j1
  %p2 = getelementptr inbounds float, ptr addrspace(1) %vec, i64 %j2
  %p3 = getelementptr inbounds float, ptr addrspace(1) %vec, i64 %j3
  %v0 = load float, ptr addrspace(1) %p0, align 4
  %v1 = load float, ptr addrspace(1) %p1, align 4
  %v2 = load float, ptr addrspace(1) %p2, align 4
  %v3 = load float, ptr addrspace(1) %p3, align 4

  %s0 = fmul float %v0, %v0
  %s1 = call float @llvm.fma.f32(float %v1, float %v1, float %s0)
  %s2 = call float @llvm.fma.f32(float %v2, float %v2, float %s1)
  %s3 = call float @llvm.fma.f32(float %v3, float %v3, float %s2)
  %tot = call float @w32_sum(float %s3)
  %mn  = fmul float %tot, 0x3F80000000000000 ; 1/128
  %me  = fadd float %mn, 1.0e-6
  %sq  = call float @llvm.sqrt.f32(float %me)
  %inv = call float @llvm.amdgcn.rcp.f32(float %sq)

  %pw0 = getelementptr inbounds float, ptr addrspace(1) %wn, i64 %j0
  %pw1 = getelementptr inbounds float, ptr addrspace(1) %wn, i64 %j1
  %pw2 = getelementptr inbounds float, ptr addrspace(1) %wn, i64 %j2
  %pw3 = getelementptr inbounds float, ptr addrspace(1) %wn, i64 %j3
  %w0  = load float, ptr addrspace(1) %pw0, align 4
  %w1  = load float, ptr addrspace(1) %pw1, align 4
  %w2  = load float, ptr addrspace(1) %pw2, align 4
  %w3  = load float, ptr addrspace(1) %pw3, align 4

  %n0 = fmul float %v0, %inv
  %x0 = fmul float %n0, %w0
  %n1 = fmul float %v1, %inv
  %x1 = fmul float %n1, %w1
  %n2 = fmul float %v2, %inv
  %x2 = fmul float %n2, %w2
  %n3 = fmul float %v3, %inv
  %x3 = fmul float %n3, %w3

  ; NeoX RoPE (head_dim=128, base=1e7): freq(i) = exp(-i * ln(1e7)/64) = exp(-i * 0.25184524454622375)
  %posf  = uitofp i32 %pos to float
  %lf0   = uitofp i32 %lane to float
  %ea0   = fmul float %lf0, -0.25184524454622375
  %fr0   = call float @fast_exp(float %ea0)
  %an0   = fmul float %posf, %fr0
  %at0   = fmul float %an0, 0x3FC45F3060000000
  %af0   = call float @llvm.floor.f32(float %at0)
  %ar0   = fsub float %at0, %af0
  %ca0   = call float @llvm.amdgcn.cos.f32(float %ar0)
  %sa0   = call float @llvm.amdgcn.sin.f32(float %ar0)
  %rx0a  = fmul float %x0, %ca0
  %rx0b  = fmul float %x2, %sa0
  %rx0   = fsub float %rx0a, %rx0b
  %rx2a  = fmul float %x0, %sa0
  %rx2   = call float @llvm.fma.f32(float %x2, float %ca0, float %rx2a)
  store float %rx0, ptr addrspace(1) %p0, align 4
  store float %rx2, ptr addrspace(1) %p2, align 4

  %l32   = add i32 %lane, 32
  %lf1   = uitofp i32 %l32 to float
  %ea1   = fmul float %lf1, -0.25184524454622375
  %fr1   = call float @fast_exp(float %ea1)
  %an1   = fmul float %posf, %fr1
  %at1   = fmul float %an1, 0x3FC45F3060000000
  %af1   = call float @llvm.floor.f32(float %at1)
  %ar1   = fsub float %at1, %af1
  %ca1   = call float @llvm.amdgcn.cos.f32(float %ar1)
  %sa1   = call float @llvm.amdgcn.sin.f32(float %ar1)
  %rx1a  = fmul float %x1, %ca1
  %rx1b  = fmul float %x3, %sa1
  %rx1   = fsub float %rx1a, %rx1b
  %rx3a  = fmul float %x1, %sa1
  %rx3   = call float @llvm.fma.f32(float %x3, float %ca1, float %rx3a)
  store float %rx1, ptr addrspace(1) %p1, align 4
  store float %rx3, ptr addrspace(1) %p3, align 4
  ret void
}

; ---------- 30. DFlash2 Inject K-Norm + NeoX RoPE + Direct VRAM Ring Scatter ----------
; Grid: (B * 2) * 32, WG: 32 (per layer)
define amdgpu_kernel void @df_inject_kv_rope_w32(
    ptr addrspace(1) noalias readonly %k_in,   ; [B, 2, 128]
    ptr addrspace(1) noalias readonly %v_in,   ; [B, 2, 128]
    ptr addrspace(1) noalias readonly %k_norm, ; [128]
    ptr addrspace(1) %ctx_k,                   ; [2048, 2, 128]
    ptr addrspace(1) %ctx_v,                   ; [2048, 2, 128]
    i32 %start_pos) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %b    = lshr i32 %gid, 1
  %h    = and i32 %gid, 1
  %pos  = add i32 %start_pos, %b
  %slot = and i32 %pos, 2047 ; pos % 2048

  %b64  = zext i32 %b to i64
  %h64  = zext i32 %h to i64
  %s64  = zext i32 %slot to i64
  %b256 = shl i64 %b64, 8
  %h128 = shl i64 %h64, 7
  %s256 = shl i64 %s64, 8
  %in_o = add i64 %b256, %h128
  %ct_o = add i64 %s256, %h128

  %ki_p = getelementptr inbounds float, ptr addrspace(1) %k_in,  i64 %in_o
  %vi_p = getelementptr inbounds float, ptr addrspace(1) %v_in,  i64 %in_o
  %ko_p = getelementptr inbounds half,  ptr addrspace(1) %ctx_k, i64 %ct_o
  %vo_p = getelementptr inbounds half,  ptr addrspace(1) %ctx_v, i64 %ct_o

  %j0   = zext i32 %lane to i64
  %j1   = add i64 %j0, 32
  %j2   = add i64 %j0, 64
  %j3   = add i64 %j0, 96

  ; Copy V directly into FP16 VRAM ring slot (2x smaller + 2x faster SWA reads!)
  %pv0 = getelementptr inbounds float, ptr addrspace(1) %vi_p, i64 %j0
  %pv1 = getelementptr inbounds float, ptr addrspace(1) %vi_p, i64 %j1
  %pv2 = getelementptr inbounds float, ptr addrspace(1) %vi_p, i64 %j2
  %pv3 = getelementptr inbounds float, ptr addrspace(1) %vi_p, i64 %j3
  %vv0 = load float, ptr addrspace(1) %pv0, align 4
  %vv1 = load float, ptr addrspace(1) %pv1, align 4
  %vv2 = load float, ptr addrspace(1) %pv2, align 4
  %vv3 = load float, ptr addrspace(1) %pv3, align 4
  %vh0 = fptrunc float %vv0 to half
  %vh1 = fptrunc float %vv1 to half
  %vh2 = fptrunc float %vv2 to half
  %vh3 = fptrunc float %vv3 to half
  %dv0 = getelementptr inbounds half, ptr addrspace(1) %vo_p, i64 %j0
  %dv1 = getelementptr inbounds half, ptr addrspace(1) %vo_p, i64 %j1
  %dv2 = getelementptr inbounds half, ptr addrspace(1) %vo_p, i64 %j2
  %dv3 = getelementptr inbounds half, ptr addrspace(1) %vo_p, i64 %j3
  store half %vh0, ptr addrspace(1) %dv0, align 2
  store half %vh1, ptr addrspace(1) %dv1, align 2
  store half %vh2, ptr addrspace(1) %dv2, align 2
  store half %vh3, ptr addrspace(1) %dv3, align 2

  ; RMSNorm + NeoX RoPE on K
  %pk0 = getelementptr inbounds float, ptr addrspace(1) %ki_p, i64 %j0
  %pk1 = getelementptr inbounds float, ptr addrspace(1) %ki_p, i64 %j1
  %pk2 = getelementptr inbounds float, ptr addrspace(1) %ki_p, i64 %j2
  %pk3 = getelementptr inbounds float, ptr addrspace(1) %ki_p, i64 %j3
  %k0  = load float, ptr addrspace(1) %pk0, align 4
  %k1  = load float, ptr addrspace(1) %pk1, align 4
  %k2  = load float, ptr addrspace(1) %pk2, align 4
  %k3  = load float, ptr addrspace(1) %pk3, align 4

  %s0  = fmul float %k0, %k0
  %s1  = call float @llvm.fma.f32(float %k1, float %k1, float %s0)
  %s2  = call float @llvm.fma.f32(float %k2, float %k2, float %s1)
  %s3  = call float @llvm.fma.f32(float %k3, float %k3, float %s2)
  %tot = call float @w32_sum(float %s3)
  %mn  = fmul float %tot, 0x3F80000000000000
  %me  = fadd float %mn, 1.0e-6
  %sq  = call float @llvm.sqrt.f32(float %me)
  %inv = call float @llvm.amdgcn.rcp.f32(float %sq)

  %pw0 = getelementptr inbounds float, ptr addrspace(1) %k_norm, i64 %j0
  %pw1 = getelementptr inbounds float, ptr addrspace(1) %k_norm, i64 %j1
  %pw2 = getelementptr inbounds float, ptr addrspace(1) %k_norm, i64 %j2
  %pw3 = getelementptr inbounds float, ptr addrspace(1) %k_norm, i64 %j3
  %w0  = load float, ptr addrspace(1) %pw0, align 4
  %w1  = load float, ptr addrspace(1) %pw1, align 4
  %w2  = load float, ptr addrspace(1) %pw2, align 4
  %w3  = load float, ptr addrspace(1) %pw3, align 4

  %nk0 = fmul float %k0, %inv
  %x0  = fmul float %nk0, %w0
  %nk1 = fmul float %k1, %inv
  %x1  = fmul float %nk1, %w1
  %nk2 = fmul float %k2, %inv
  %x2  = fmul float %nk2, %w2
  %nk3 = fmul float %k3, %inv
  %x3  = fmul float %nk3, %w3

  %posf = uitofp i32 %pos to float
  %lf0  = uitofp i32 %lane to float
  %ea0  = fmul float %lf0, -0.25184524454622375
  %fr0  = call float @fast_exp(float %ea0)
  %an0  = fmul float %posf, %fr0
  %at0  = fmul float %an0, 0x3FC45F3060000000
  %af0  = call float @llvm.floor.f32(float %at0)
  %ar0  = fsub float %at0, %af0
  %ca0  = call float @llvm.amdgcn.cos.f32(float %ar0)
  %sa0  = call float @llvm.amdgcn.sin.f32(float %ar0)
  %rx0a = fmul float %x0, %ca0
  %rx0b = fmul float %x2, %sa0
  %rx0  = fsub float %rx0a, %rx0b
  %rx2a = fmul float %x0, %sa0
  %rx2  = call float @llvm.fma.f32(float %x2, float %ca0, float %rx2a)

  %l32  = add i32 %lane, 32
  %lf1  = uitofp i32 %l32 to float
  %ea1  = fmul float %lf1, -0.25184524454622375
  %fr1  = call float @fast_exp(float %ea1)
  %an1  = fmul float %posf, %fr1
  %at1  = fmul float %an1, 0x3FC45F3060000000
  %af1  = call float @llvm.floor.f32(float %at1)
  %ar1  = fsub float %at1, %af1
  %ca1  = call float @llvm.amdgcn.cos.f32(float %ar1)
  %sa1  = call float @llvm.amdgcn.sin.f32(float %ar1)
  %rx1a = fmul float %x1, %ca1
  %rx1b = fmul float %x3, %sa1
  %rx1  = fsub float %rx1a, %rx1b
  %rx3a = fmul float %x1, %sa1
  %rx3  = call float @llvm.fma.f32(float %x3, float %ca1, float %rx3a)

  %dk0 = getelementptr inbounds half, ptr addrspace(1) %ko_p, i64 %j0
  %dk1 = getelementptr inbounds half, ptr addrspace(1) %ko_p, i64 %j1
  %dk2 = getelementptr inbounds half, ptr addrspace(1) %ko_p, i64 %j2
  %dk3 = getelementptr inbounds half, ptr addrspace(1) %ko_p, i64 %j3
  %kh0 = fptrunc float %rx0 to half
  %kh1 = fptrunc float %rx1 to half
  %kh2 = fptrunc float %rx2 to half
  %kh3 = fptrunc float %rx3 to half
  store half %kh0, ptr addrspace(1) %dk0, align 2
  store half %kh1, ptr addrspace(1) %dk1, align 2
  store half %kh2, ptr addrspace(1) %dk2, align 2
  store half %kh3, ptr addrspace(1) %dk3, align 2
  ret void
}

; ---------- 31. v2.11.0 Shared-KV 4-Wave FP16 WMMA DFlash2 SWA FlashAttention (16Q/2KV, head_dim=128) ----------
; Grid: 8 * 128 (8 WGs = 2 KV heads x 4 head-pairs, each WG packs 2 Q-heads x B<=8 = 16 rows into FP16 WMMA!)
; Q[16, 128] cached ONCE in 4 KB LDS (0 VGPR spills, ~110 VGPRs!), 4 waves split n_ctx<=2048 (ZERO barriers in KV loop!)
@lds_df_m = internal addrspace(3) global [4 x [16 x float]] undef, align 4
@lds_df_l = internal addrspace(3) global [4 x [16 x float]] undef, align 4
@lds_df_q = internal addrspace(3) global [16 x [16 x <8 x half>]] undef, align 16
@lds_df_o = internal addrspace(3) global [4 x [128 x [2 x <8 x half>]]] undef, align 16

define internal fastcc void @df_st_v8(i32 %wave, i32 %d0, i32 %t, <8 x half> %v) alwaysinline {
  br label %sl
sl:
  %j  = phi i32 [ 0, %0 ], [ %jn, %sl ]
  %dj = add nuw i32 %d0, %j
  %ej = extractelement <8 x half> %v, i32 %j
  %pj = getelementptr inbounds [4 x [128 x [16 x half]]], ptr addrspace(3) @lds_df_o, i32 0, i32 %wave, i32 %dj, i32 %t
  store half %ej, ptr addrspace(3) %pj, align 2
  %jn = add nuw i32 %j, 1
  %jc = icmp ult i32 %jn, 8
  br i1 %jc, label %sl, label %sd, !llvm.loop !0
sd:
  ret void
}

define internal fastcc <16 x half> @df_ld_vt16(i32 %wave, i32 %d) alwaysinline {
  %p0 = getelementptr inbounds [4 x [128 x [2 x <8 x half>]]], ptr addrspace(3) @lds_df_o, i32 0, i32 %wave, i32 %d, i32 0
  %p1 = getelementptr inbounds [4 x [128 x [2 x <8 x half>]]], ptr addrspace(3) @lds_df_o, i32 0, i32 %wave, i32 %d, i32 1
  %h0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %h1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r  = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r
}

define internal fastcc <8 x half> @df_ld_f32_to_h8(ptr addrspace(1) %p) alwaysinline {
  %p1 = getelementptr inbounds float, ptr addrspace(1) %p, i64 4
  %f0 = load <4 x float>, ptr addrspace(1) %p,  align 16
  %f1 = load <4 x float>, ptr addrspace(1) %p1, align 16
  %h0 = fptrunc <4 x float> %f0 to <4 x half>
  %h1 = fptrunc <4 x float> %f1 to <4 x half>
  %r  = shufflevector <4 x half> %h0, <4 x half> %h1, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  ret <8 x half> %r
}

define amdgpu_kernel void @df_swa_attn_w32(
    ptr addrspace(1) noalias readonly %q_blk,  ; [B, 16, 128] F32
    ptr addrspace(1) noalias readonly %k_blk,  ; [B, 2, 128] F32
    ptr addrspace(1) noalias readonly %v_blk,  ; [B, 2, 128] F32
    ptr addrspace(1) noalias readonly %ctx_k,  ; [2048, 2, 128] FP16
    ptr addrspace(1) noalias readonly %ctx_v,  ; [2048, 2, 128] FP16
    ptr addrspace(1) noalias writeonly %out,   ; [B, 16, 128] F32
    i32 %n_ctx,
    i32 %B) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x() ; 0..127
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x(); 0..7
  %wave  = lshr i32 %tid, 5                      ; 0..3
  %lane  = and i32 %tid, 31
  %l16   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4
  %p16_l = xor i32 %lane, 16
  %p16_a = shl nuw i32 %p16_l, 2
  %is_w0 = icmp eq i32 %wave, 0

  %kvh   = lshr i32 %gid, 2                      ; 0 or 1
  %h0    = shl nuw i32 %gid, 1                   ; 0,2,4,6,8,10,12,14
  %is_h1 = lshr i32 %l16, 3                      ; 0 (l16=0..7) or 1 (l16=8..15)
  %b_raw = and i32 %l16, 7
  %Bm1   = sub i32 %B, 1
  %b_ok  = icmp ult i32 %b_raw, %B
  %b_cl  = select i1 %b_ok, i32 %b_raw, i32 %Bm1
  %h_abs = add nuw i32 %h0, %is_h1

  %b_cl64 = zext i32 %b_cl to i64
  %h_a64  = zext i32 %h_abs to i64
  %q_o0   = shl nuw i64 %b_cl64, 11
  %q_o1   = shl nuw i64 %h_a64, 7
  %q_off  = add nuw i64 %q_o0, %q_o1

  ; Cooperative 128-thread load of Q[16, 128] * (1/sqrt(128)*log2e) into 4 KB @lds_df_q!
  ; Each thread loads 2 chunks of 8 floats (= 16 elems): qrow = tid >> 3 (0..15), qc = (tid & 7) * 2 (0,2..14)
  %qr_l   = lshr i32 %tid, 3
  %qc0    = shl nuw i32 %tid, 1
  %qc_l   = and i32 %qc0, 14
  %q_ish1 = lshr i32 %qr_l, 3
  %q_br   = and i32 %qr_l, 7
  %q_bok  = icmp ult i32 %q_br, %B
  %q_bcl  = select i1 %q_bok, i32 %q_br, i32 %Bm1
  %q_ha   = add nuw i32 %h0, %q_ish1
  %q_b64  = zext i32 %q_bcl to i64
  %q_h64  = zext i32 %q_ha to i64
  %q_d0   = shl nuw i32 %qc_l, 3
  %q_d64  = zext i32 %q_d0 to i64
  %ql_o0  = shl nuw i64 %q_b64, 11
  %ql_o1  = shl nuw i64 %q_h64, 7
  %ql_o2  = add nuw i64 %ql_o0, %ql_o1
  %ql_off = add nuw i64 %ql_o2, %q_d64
  %pql0   = getelementptr inbounds float, ptr addrspace(1) %q_blk, i64 %ql_off
  br label %ql_lp
ql_lp:
  %qi     = phi i32 [ 0, %entry ], [ %qi_n, %ql_lp ]
  %qi8    = shl nuw i32 %qi, 3
  %qi8_64 = zext i32 %qi8 to i64
  %pql_i  = getelementptr inbounds float, ptr addrspace(1) %pql0, i64 %qi8_64
  %pql_i1 = getelementptr inbounds float, ptr addrspace(1) %pql_i, i64 4
  %qf0    = load <4 x float>, ptr addrspace(1) %pql_i,  align 16
  %qf1    = load <4 x float>, ptr addrspace(1) %pql_i1, align 16
  %qs0    = fmul <4 x float> %qf0, <float 0x3FC0527DC0000000, float 0x3FC0527DC0000000, float 0x3FC0527DC0000000, float 0x3FC0527DC0000000>
  %qs1    = fmul <4 x float> %qf1, <float 0x3FC0527DC0000000, float 0x3FC0527DC0000000, float 0x3FC0527DC0000000, float 0x3FC0527DC0000000>
  %qh0    = fptrunc <4 x float> %qs0 to <4 x half>
  %qh1    = fptrunc <4 x float> %qs1 to <4 x half>
  %qha    = shufflevector <4 x half> %qh0, <4 x half> %qh1, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %qc_i   = add nuw i32 %qc_l, %qi
  %plq_i  = getelementptr inbounds [16 x [16 x <8 x half>]], ptr addrspace(3) @lds_df_q, i32 0, i32 %qr_l, i32 %qc_i
  store <8 x half> %qha, ptr addrspace(3) %plq_i, align 16
  %qi_n   = add nuw i32 %qi, 1
  %qic    = icmp ult i32 %qi_n, 2
  br i1 %qic, label %ql_lp, label %ql_done, !llvm.loop !0
ql_done:
  call void @wg_barrier()

  %kvh64  = zext i32 %kvh to i64
  %kvh128 = shl nuw i64 %kvh64, 7
  %h64    = shl nuw i32 %half, 6
  %h64_64 = zext i32 %h64 to i64
  %ncm1   = sub i32 %n_ctx, 1
  %nc15   = add i32 %n_ctx, 15
  %ntiles = lshr i32 %nc15, 4
  %nt3    = add i32 %ntiles, 3
  %qsz    = lshr i32 %nt3, 2
  %t0_r   = mul i32 %wave, %qsz
  %t1_r   = add i32 %t0_r, %qsz
  %t0_ok  = icmp ult i32 %t0_r, %ntiles
  %tl_beg = select i1 %t0_ok, i32 %t0_r, i32 %ntiles
  %t1_ok  = icmp ult i32 %t1_r, %ntiles
  %tl_end0 = select i1 %t1_ok, i32 %t1_r, i32 %ntiles
  ; Wave 0 appends 1 extra iteration (tl == tl_end0, flagged by is_blk) for k_blk/v_blk!
  %tl_end = select i1 %is_w0, i32 %tl_end0, i32 %tl_end0
  %tot_it = sub i32 %tl_end0, %tl_beg
  %n_iter = add i32 %tot_it, 1
  %w_iter = select i1 %is_w0, i32 %n_iter, i32 %tot_it

  %vd0 = add nuw i32 %l16, 0
  %vd1 = add nuw i32 %l16, 16
  %vd2 = add nuw i32 %l16, 32
  %vd3 = add nuw i32 %l16, 48
  %vd4 = add nuw i32 %l16, 64
  %vd5 = add nuw i32 %l16, 80
  %vd6 = add nuw i32 %l16, 96
  %vd7 = add nuw i32 %l16, 112
  br label %t_loop

t_loop:
  %it = phi i32 [ 0, %ql_done ], [ %it_n, %t_next ]
  %m  = phi float [ -1.0e30, %ql_done ], [ %m_n, %t_next ]
  %ls = phi float [ 0.0, %ql_done ], [ %ls_n, %t_next ]
  %o0 = phi <8 x float> [ zeroinitializer, %ql_done ], [ %o0_n, %t_next ]
  %o1 = phi <8 x float> [ zeroinitializer, %ql_done ], [ %o1_n, %t_next ]
  %o2 = phi <8 x float> [ zeroinitializer, %ql_done ], [ %o2_n, %t_next ]
  %o3 = phi <8 x float> [ zeroinitializer, %ql_done ], [ %o3_n, %t_next ]
  %o4 = phi <8 x float> [ zeroinitializer, %ql_done ], [ %o4_n, %t_next ]
  %o5 = phi <8 x float> [ zeroinitializer, %ql_done ], [ %o5_n, %t_next ]
  %o6 = phi <8 x float> [ zeroinitializer, %ql_done ], [ %o6_n, %t_next ]
  %o7 = phi <8 x float> [ zeroinitializer, %ql_done ], [ %o7_n, %t_next ]
  %ct = icmp ult i32 %it, %w_iter
  br i1 %ct, label %t_body, label %st_ml

t_body:
  %is_blk = icmp eq i32 %it, %tot_it
  %tl     = add nuw i32 %tl_beg, %it
  %tb     = shl nuw i32 %tl, 4
  %tr_c0  = add nuw i32 %tb, %l16
  %tr_cok = icmp ult i32 %tr_c0, %n_ctx
  %tr_c   = select i1 %tr_cok, i32 %tr_c0, i32 %ncm1
  %tr_bok = icmp ult i32 %l16, %B
  %tr_b   = select i1 %tr_bok, i32 %l16, i32 %Bm1
  %tr     = select i1 %is_blk, i32 %tr_b, i32 %tr_c
  %tr64   = zext i32 %tr to i64
  %t256   = shl nuw i64 %tr64, 8
  %kvo    = add nuw i64 %t256, %kvh128
  %pk_h   = getelementptr inbounds half,  ptr addrspace(1) %ctx_k, i64 %kvo
  %pk_f   = getelementptr inbounds float, ptr addrspace(1) %k_blk, i64 %kvo
  br label %qk_loop

qk_loop:
  %qk  = phi i32 [ 0, %t_body ], [ %qk_n, %qk_done ]
  %sp  = phi <8 x float> [ zeroinitializer, %t_body ], [ %sn, %qk_done ]
  %qd0 = shl nuw i32 %qk, 4
  %qd6 = zext i32 %qd0 to i64
  %qc_a = shl nuw i32 %qk, 1
  %qc_b = or i32 %qc_a, 1
  %pqa  = getelementptr inbounds [16 x [16 x <8 x half>]], ptr addrspace(3) @lds_df_q, i32 0, i32 %l16, i32 %qc_a
  %pqb  = getelementptr inbounds [16 x [16 x <8 x half>]], ptr addrspace(3) @lds_df_q, i32 0, i32 %l16, i32 %qc_b
  %qa8  = load <8 x half>, ptr addrspace(3) %pqa, align 16
  %qb8  = load <8 x half>, ptr addrspace(3) %pqb, align 16
  %q16  = shufflevector <8 x half> %qa8, <8 x half> %qb8, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  br i1 %is_blk, label %qk_f32, label %qk_f16
qk_f16:
  %pkh = getelementptr inbounds half, ptr addrspace(1) %pk_h, i64 %qd6
  %kh16 = call fastcc <16 x half> @ld_q16_log2e(ptr addrspace(1) %pkh)
  br label %qk_done
qk_f32:
  %pkf0 = getelementptr inbounds float, ptr addrspace(1) %pk_f, i64 %qd6
  %pkf1 = getelementptr inbounds float, ptr addrspace(1) %pkf0, i64 8
  %kf0  = call fastcc <8 x half> @df_ld_f32_to_h8(ptr addrspace(1) %pkf0)
  %kf1  = call fastcc <8 x half> @df_ld_f32_to_h8(ptr addrspace(1) %pkf1)
  %kf16 = shufflevector <8 x half> %kf0, <8 x half> %kf1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  br label %qk_done
qk_done:
  %k16 = phi <16 x half> [ %kh16, %qk_f16 ], [ %kf16, %qk_f32 ]
  %sn  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k16, <16 x half> %q16, <8 x float> %sp)
  %qk_n = add nuw i32 %qk, 1
  %qkc  = icmp ult i32 %qk_n, 8
  br i1 %qkc, label %qk_loop, label %sm_chk, !llvm.loop !0

sm_chk:
  %tb15   = add nuw i32 %tb, 15
  %c_full = icmp ult i32 %tb15, %n_ctx
  %t_lim  = select i1 %is_blk, i32 %Bm1, i32 %ncm1
  %t_base = select i1 %is_blk, i32 0, i32 %tb
  %skip_m = select i1 %is_blk, i1 false, i1 %c_full
  br i1 %skip_m, label %sm_go, label %sm_msk
sm_msk:
  %t0_h = add nuw i32 %t_base, %half
  %sn_m = call fastcc <8 x float> @mask8(<8 x float> %sn, i32 %t0_h, i32 %t_lim)
  br label %sm_go
sm_go:
  %sf   = phi <8 x float> [ %sn, %sm_chk ], [ %sn_m, %sm_msk ]
  %m_l  = call fastcc float @max8(<8 x float> %sf)
  %m_o  = call fastcc float @swap16_f32(float %m_l, i32 %p16_a)
  %m_b  = call float @llvm.maxnum.f32(float %m_l, float %m_o)
  %m_n  = call float @llvm.maxnum.f32(float %m, float %m_b)
  %dm   = fsub float %m, %m_n
  %al   = call float @llvm.exp2.f32(float %dm)
  %ep   = call fastcc { <8 x half>, float } @exp8_f16(<8 x float> %sf, float %m_n)
  %ph   = extractvalue { <8 x half>, float } %ep, 0
  %sl_l = extractvalue { <8 x half>, float } %ep, 1
  %sl_o = call fastcc float @swap16_f32(float %sl_l, i32 %p16_a)
  %sl_b = fadd float %sl_l, %sl_o
  %ls_n = call float @llvm.fma.f32(float %ls, float %al, float %sl_b)
  %p16  = call fastcc <16 x half> @pack_p16(<8 x half> %ph, i32 %p16_a, i32 %half)

  ; Load & transpose V[16, 128] into wave-private LDS (8 iterations x 8 elems = 64/lane, ZERO wg_barrier!)
  %vo   = add nuw i64 %kvo, %h64_64
  %pv_h = getelementptr inbounds half,  ptr addrspace(1) %ctx_v, i64 %vo
  %pv_f = getelementptr inbounds float, ptr addrspace(1) %v_blk, i64 %vo
  br label %v_loop

v_loop:
  %vi  = phi i32 [ 0, %sm_go ], [ %vi_n, %v_done ]
  %vd8 = shl nuw i32 %vi, 3
  %vd_i64 = zext i32 %vd8 to i64
  br i1 %is_blk, label %v_f32, label %v_f16
v_f16:
  %pvh = getelementptr inbounds half, ptr addrspace(1) %pv_h, i64 %vd_i64
  %vh8 = load <8 x half>, ptr addrspace(1) %pvh, align 16
  br label %v_done
v_f32:
  %pvf = getelementptr inbounds float, ptr addrspace(1) %pv_f, i64 %vd_i64
  %vf8 = call fastcc <8 x half> @df_ld_f32_to_h8(ptr addrspace(1) %pvf)
  br label %v_done
v_done:
  %v8  = phi <8 x half> [ %vh8, %v_f16 ], [ %vf8, %v_f32 ]
  %dst = add nuw i32 %h64, %vd8
  call fastcc void @df_st_v8(i32 %wave, i32 %dst, i32 %l16, <8 x half> %v8)
  %vi_n = add nuw i32 %vi, 1
  %vic  = icmp ult i32 %vi_n, 8
  br i1 %vic, label %v_loop, label %pv_go, !llvm.loop !0

pv_go:
  call void @llvm.amdgcn.wave.barrier()
  %a0   = insertelement <8 x float> undef, float %al, i32 0
  %a8   = shufflevector <8 x float> %a0, <8 x float> undef, <8 x i32> zeroinitializer
  %os0  = fmul <8 x float> %o0, %a8
  %os1  = fmul <8 x float> %o1, %a8
  %os2  = fmul <8 x float> %o2, %a8
  %os3  = fmul <8 x float> %o3, %a8
  %os4  = fmul <8 x float> %o4, %a8
  %os5  = fmul <8 x float> %o5, %a8
  %os6  = fmul <8 x float> %o6, %a8
  %os7  = fmul <8 x float> %o7, %a8
  %vt0  = call fastcc <16 x half> @df_ld_vt16(i32 %wave, i32 %vd0)
  %o0_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vt0, <16 x half> %p16, <8 x float> %os0)
  %vt1  = call fastcc <16 x half> @df_ld_vt16(i32 %wave, i32 %vd1)
  %o1_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vt1, <16 x half> %p16, <8 x float> %os1)
  %vt2  = call fastcc <16 x half> @df_ld_vt16(i32 %wave, i32 %vd2)
  %o2_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vt2, <16 x half> %p16, <8 x float> %os2)
  %vt3  = call fastcc <16 x half> @df_ld_vt16(i32 %wave, i32 %vd3)
  %o3_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vt3, <16 x half> %p16, <8 x float> %os3)
  %vt4  = call fastcc <16 x half> @df_ld_vt16(i32 %wave, i32 %vd4)
  %o4_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vt4, <16 x half> %p16, <8 x float> %os4)
  %vt5  = call fastcc <16 x half> @df_ld_vt16(i32 %wave, i32 %vd5)
  %o5_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vt5, <16 x half> %p16, <8 x float> %os5)
  %vt6  = call fastcc <16 x half> @df_ld_vt16(i32 %wave, i32 %vd6)
  %o6_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vt6, <16 x half> %p16, <8 x float> %os6)
  %vt7  = call fastcc <16 x half> @df_ld_vt16(i32 %wave, i32 %vd7)
  %o7_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vt7, <16 x half> %p16, <8 x float> %os7)
  br label %t_next

t_next:
  %it_n = add nuw i32 %it, 1
  br label %t_loop

st_ml:
  %is_h0 = icmp eq i32 %half, 0
  br i1 %is_h0, label %wr_ml, label %ml_sync
wr_ml:
  %plm = getelementptr inbounds [4 x [16 x float]], ptr addrspace(3) @lds_df_m, i32 0, i32 %wave, i32 %l16
  %pll = getelementptr inbounds [4 x [16 x float]], ptr addrspace(3) @lds_df_l, i32 0, i32 %wave, i32 %l16
  store float %m,  ptr addrspace(3) %plm, align 4
  store float %ls, ptr addrspace(3) %pll, align 4
  br label %ml_sync
ml_sync:
  call void @wg_barrier()
  br label %mg_max
mg_max:
  %mi_i = phi i32 [ 0, %ml_sync ], [ %mi_n, %mg_max ]
  %mg_p = phi float [ -1.0e30, %ml_sync ], [ %mg, %mg_max ]
  %pm_i = getelementptr inbounds [4 x [16 x float]], ptr addrspace(3) @lds_df_m, i32 0, i32 %mi_i, i32 %l16
  %mv_i = load float, ptr addrspace(3) %pm_i, align 4
  %mg   = call float @llvm.maxnum.f32(float %mg_p, float %mv_i)
  %mi_n = add nuw i32 %mi_i, 1
  %mic  = icmp ult i32 %mi_n, 4
  br i1 %mic, label %mg_max, label %mg_sum, !llvm.loop !0
mg_sum:
  %li_i = phi i32 [ 0, %mg_max ], [ %li_n, %mg_sum ]
  %lt_p = phi float [ 0.0, %mg_max ], [ %ltot, %mg_sum ]
  %pm_s = getelementptr inbounds [4 x [16 x float]], ptr addrspace(3) @lds_df_m, i32 0, i32 %li_i, i32 %l16
  %pl_s = getelementptr inbounds [4 x [16 x float]], ptr addrspace(3) @lds_df_l, i32 0, i32 %li_i, i32 %l16
  %mv_s = load float, ptr addrspace(3) %pm_s, align 4
  %lv_s = load float, ptr addrspace(3) %pl_s, align 4
  %dm_s = fsub float %mv_s, %mg
  %ew_s = call float @llvm.exp2.f32(float %dm_s)
  %ltot = call float @llvm.fma.f32(float %lv_s, float %ew_s, float %lt_p)
  %li_n = add nuw i32 %li_i, 1
  %lic  = icmp ult i32 %li_n, 4
  br i1 %lic, label %mg_sum, label %mg_prep, !llvm.loop !0
mg_prep:
  %invl = call float @llvm.amdgcn.rcp.f32(float %ltot)
  %dmy  = fsub float %m, %mg
  %emy  = call float @llvm.exp2.f32(float %dmy)
  %smy  = fmul float %emy, %invl
  %wm0  = insertelement <8 x float> undef, float %smy, i32 0
  %wmy  = shufflevector <8 x float> %wm0, <8 x float> undef, <8 x i32> zeroinitializer
  %p_m0 = getelementptr inbounds [4 x [4 x [32 x <8 x float>]]], ptr addrspace(3) @lds_df_o, i32 0, i32 %wave, i32 0, i32 %lane
  %p_m1 = getelementptr inbounds [4 x [4 x [32 x <8 x float>]]], ptr addrspace(3) @lds_df_o, i32 0, i32 %wave, i32 1, i32 %lane
  %p_m2 = getelementptr inbounds [4 x [4 x [32 x <8 x float>]]], ptr addrspace(3) @lds_df_o, i32 0, i32 %wave, i32 2, i32 %lane
  %p_m3 = getelementptr inbounds [4 x [4 x [32 x <8 x float>]]], ptr addrspace(3) @lds_df_o, i32 0, i32 %wave, i32 3, i32 %lane
  %po_b = getelementptr inbounds float, ptr addrspace(1) %out, i64 %q_off
  %do_w = and i1 %is_w0, %b_ok
  br label %mg_pass

mg_pass:
  %mp   = phi i32 [ 0, %mg_prep ], [ 1, %mg_pnext ]
  %is1  = icmp eq i32 %mp, 1
  %q0   = select i1 %is1, <8 x float> %o4, <8 x float> %o0
  %q1   = select i1 %is1, <8 x float> %o5, <8 x float> %o1
  %q2   = select i1 %is1, <8 x float> %o6, <8 x float> %o2
  %q3   = select i1 %is1, <8 x float> %o7, <8 x float> %o3
  %sq0  = fmul <8 x float> %q0, %wmy
  %sq1  = fmul <8 x float> %q1, %wmy
  %sq2  = fmul <8 x float> %q2, %wmy
  %sq3  = fmul <8 x float> %q3, %wmy
  store <8 x float> %sq0, ptr addrspace(3) %p_m0, align 16
  store <8 x float> %sq1, ptr addrspace(3) %p_m1, align 16
  store <8 x float> %sq2, ptr addrspace(3) %p_m2, align 16
  store <8 x float> %sq3, ptr addrspace(3) %p_m3, align 16
  call void @wg_barrier()
  br i1 %do_w, label %mg_c, label %mg_pnext

mg_c:
  %mc   = phi i32 [ 0, %mg_pass ], [ %mc_n, %st_done ]
  %p_r0 = getelementptr inbounds [4 x [4 x [32 x <8 x float>]]], ptr addrspace(3) @lds_df_o, i32 0, i32 0, i32 %mc, i32 %lane
  %p_r1 = getelementptr inbounds [4 x [4 x [32 x <8 x float>]]], ptr addrspace(3) @lds_df_o, i32 0, i32 1, i32 %mc, i32 %lane
  %p_r2 = getelementptr inbounds [4 x [4 x [32 x <8 x float>]]], ptr addrspace(3) @lds_df_o, i32 0, i32 2, i32 %mc, i32 %lane
  %p_r3 = getelementptr inbounds [4 x [4 x [32 x <8 x float>]]], ptr addrspace(3) @lds_df_o, i32 0, i32 3, i32 %mc, i32 %lane
  %rv0  = load <8 x float>, ptr addrspace(3) %p_r0, align 16
  %rv1  = load <8 x float>, ptr addrspace(3) %p_r1, align 16
  %rv2  = load <8 x float>, ptr addrspace(3) %p_r2, align 16
  %rv3  = load <8 x float>, ptr addrspace(3) %p_r3, align 16
  %ms01 = fadd <8 x float> %rv0, %rv1
  %ms02 = fadd <8 x float> %ms01, %rv2
  %mof  = fadd <8 x float> %ms02, %rv3
  %mp4  = shl nuw i32 %mp, 2
  %ck   = add nuw i32 %mp4, %mc
  %ck16 = shl nuw i32 %ck, 4
  %d_b  = add nuw i32 %ck16, %half
  br label %st_e
st_e:
  %ei   = phi i32 [ 0, %mg_c ], [ %ei_n, %st_e ]
  %e2   = shl nuw i32 %ei, 1
  %di   = add nuw i32 %d_b, %e2
  %di64 = zext i32 %di to i64
  %pe   = getelementptr inbounds float, ptr addrspace(1) %po_b, i64 %di64
  %fe   = extractelement <8 x float> %mof, i32 %ei
  store float %fe, ptr addrspace(1) %pe, align 4
  %ei_n = add nuw i32 %ei, 1
  %eic  = icmp ult i32 %ei_n, 8
  br i1 %eic, label %st_e, label %st_done, !llvm.loop !0
st_done:
  %mc_n = add nuw i32 %mc, 1
  %mck  = icmp ult i32 %mc_n, 4
  br i1 %mck, label %mg_c, label %mg_pnext, !llvm.loop !0

mg_pnext:
  call void @wg_barrier()
  br i1 %is1, label %done, label %mg_pass, !llvm.loop !0

done:
  ret void
}


; ============================================================================
; Stage 5B + 5C: B=128 High-Throughput Prefill Kernels (GDN Chunk + HC + MoE)
; ============================================================================

@lds_moe_cnt = internal addrspace(3) global i32 undef, align 4

define internal float @dot4_f32(<4 x float> %a, <4 x float> %b) alwaysinline {
  %m  = fmul <4 x float> %a, %b
  %e0 = extractelement <4 x float> %m, i32 0
  %e1 = extractelement <4 x float> %m, i32 1
  %e2 = extractelement <4 x float> %m, i32 2
  %e3 = extractelement <4 x float> %m, i32 3
  %s0 = fadd float %e0, %e1
  %s1 = fadd float %e2, %e3
  %s  = fadd float %s0, %s1
  ret float %s
}

define internal <4 x float> @bf16x4_to_f32x4(<4 x i16> %v) alwaysinline {
  %z  = zext <4 x i16> %v to <4 x i32>
  %sh = shl <4 x i32> %z, <i32 16, i32 16, i32 16, i32 16>
  %f  = bitcast <4 x i32> %sh to <4 x float>
  ret <4 x float> %f
}

define internal <4 x i16> @f32x4_to_bf16x4(<4 x float> %v) alwaysinline {
  %i  = bitcast <4 x float> %v to <4 x i32>
  %l  = lshr <4 x i32> %i, <i32 16, i32 16, i32 16, i32 16>
  %b  = and <4 x i32> %l, <i32 1, i32 1, i32 1, i32 1>
  %r0 = add <4 x i32> %i, <i32 32767, i32 32767, i32 32767, i32 32767>
  %r1 = add <4 x i32> %r0, %b
  %hi = lshr <4 x i32> %r1, <i32 16, i32 16, i32 16, i32 16>
  %bf = trunc <4 x i32> %hi to <4 x i16>
  ret <4 x i16> %bf
}


; ---------- 36. Batched GDN Output RMSNorm(128) * sigmoid(z) (Grid = B * 32 * 32, WG = 32) ----------
; (gdn_norm_gate_batch_w32 merged into unified kernel)


; ---------- 38. Batched HC Combine (Grid = B * 2048, WG = 256) ----------
define amdgpu_kernel void @hc_combine_batch_w32(
    ptr addrspace(1) %res_hc_all,
    ptr addrspace(1) noalias readonly %cur_all,
    ptr addrspace(1) noalias readonly %lo_inject_all,
    i32 %down_N) #2 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %b    = lshr i32 %gid, 3
  %blk  = and i32 %gid, 7
  %b64  = zext i32 %b to i64
  %b8k  = shl i64 %b64, 13
  %b2k  = shl i64 %b64, 11
  %dn64 = zext i32 %down_N to i64
  %io0  = mul i64 %b64, %dn64
  %ioff = add i64 %io0, 256

  %res_hc  = getelementptr inbounds float, ptr addrspace(1) %res_hc_all, i64 %b8k
  %cur     = getelementptr inbounds float, ptr addrspace(1) %cur_all, i64 %b2k
  %inject4 = getelementptr inbounds float, ptr addrspace(1) %lo_inject_all, i64 %ioff

  %g256 = shl i32 %blk, 8
  %i    = add i32 %tid, %g256
  %i64  = zext i32 %i to i64

  %pc   = getelementptr inbounds float, ptr addrspace(1) %cur, i64 %i64
  %vc   = load float, ptr addrspace(1) %pc, align 4
  %is_bc = icmp eq ptr addrspace(1) %lo_inject_all, null
  br i1 %is_bc, label %bcast, label %comb

bcast:
  %bp0 = getelementptr inbounds float, ptr addrspace(1) %res_hc, i64 %i64
  %bi1 = add i64 %i64, 2048
  %bp1 = getelementptr inbounds float, ptr addrspace(1) %res_hc, i64 %bi1
  %bi2 = add i64 %i64, 4096
  %bp2 = getelementptr inbounds float, ptr addrspace(1) %res_hc, i64 %bi2
  %bi3 = add i64 %i64, 6144
  %bp3 = getelementptr inbounds float, ptr addrspace(1) %res_hc, i64 %bi3
  store float %vc, ptr addrspace(1) %bp0, align 4
  store float %vc, ptr addrspace(1) %bp1, align 4
  store float %vc, ptr addrspace(1) %bp2, align 4
  store float %vc, ptr addrspace(1) %bp3, align 4
  ret void

comb:
  %in4  = load <4 x float>, ptr addrspace(1) %inject4, align 16
  %e0   = extractelement <4 x float> %in4, i32 0
  %sw0  = call float @sigmoid_f32(float %e0)
  %w0   = fmul float %sw0, 2.0
  %e1   = extractelement <4 x float> %in4, i32 1
  %sw1  = call float @sigmoid_f32(float %e1)
  %w1   = fmul float %sw1, 2.0
  %e2   = extractelement <4 x float> %in4, i32 2
  %sw2  = call float @sigmoid_f32(float %e2)
  %w2   = fmul float %sw2, 2.0
  %e3   = extractelement <4 x float> %in4, i32 3
  %sw3  = call float @sigmoid_f32(float %e3)
  %w3   = fmul float %sw3, 2.0

  %p0 = getelementptr inbounds float, ptr addrspace(1) %res_hc, i64 %i64
  %r0 = load float, ptr addrspace(1) %p0, align 4
  %o0 = call float @llvm.fma.f32(float %vc, float %w0, float %r0)
  store float %o0, ptr addrspace(1) %p0, align 4

  %i1 = add i64 %i64, 2048
  %p1 = getelementptr inbounds float, ptr addrspace(1) %res_hc, i64 %i1
  %r1 = load float, ptr addrspace(1) %p1, align 4
  %o1 = call float @llvm.fma.f32(float %vc, float %w1, float %r1)
  store float %o1, ptr addrspace(1) %p1, align 4

  %i2 = add i64 %i64, 4096
  %p2 = getelementptr inbounds float, ptr addrspace(1) %res_hc, i64 %i2
  %r2 = load float, ptr addrspace(1) %p2, align 4
  %o2 = call float @llvm.fma.f32(float %vc, float %w2, float %r2)
  store float %o2, ptr addrspace(1) %p2, align 4

  %i3 = add i64 %i64, 6144
  %p3 = getelementptr inbounds float, ptr addrspace(1) %res_hc, i64 %i3
  %r3 = load float, ptr addrspace(1) %p3, align 4
  %o3 = call float @llvm.fma.f32(float %vc, float %w3, float %r3)
  store float %o3, ptr addrspace(1) %p3, align 4
  ret void
}


; ---------- 39B. Copy HC-Mixed Feature (e->cur) to DFlash2 Taps (dflash.target_feature=hc_mixed!) ----------
; Grid: B * 2048 threads (WG = 256). Copies cur[b*2048 + i] -> taps_all[b*10240 + tap_idx*2048 + i]!
define amdgpu_kernel void @copy_cur_to_taps_batch_w32(
    ptr addrspace(1) noalias readonly %cur_all,
    ptr addrspace(1) noalias writeonly %taps_all,
    i32 %tap_idx) #2 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %b    = lshr i32 %gid, 3
  %blk  = and i32 %gid, 7
  %g256 = shl i32 %blk, 8
  %i    = add i32 %tid, %g256
  %i64  = zext i32 %i to i64
  %b64  = zext i32 %b to i64
  %b2k  = shl i64 %b64, 11
  %src  = add i64 %b2k, %i64
  %ps   = getelementptr inbounds float, ptr addrspace(1) %cur_all, i64 %src
  %val  = load float, ptr addrspace(1) %ps, align 4

  %b10k = mul i64 %b64, 10240
  %t64  = zext i32 %tap_idx to i64
  %t2k  = shl i64 %t64, 11
  %o0   = add i64 %b10k, %t2k
  %o1   = add i64 %o0, %i64
  %po   = getelementptr inbounds float, ptr addrspace(1) %taps_all, i64 %o1
  store float %val, ptr addrspace(1) %po, align 4
  ret void
}


; ---------- 42. Batched BF16 GEMM (B in 1..8) for Layer 1 PLE Key/Value ----------
; (gemm_bf16_batch_w32 merged into unified kernel)

; ---------- 43. Exp P5a: 256x Parallel LDS-Atomic Compact MoE Expert Grouping (B <= 2048)! ----------
; Grid: 1 WG x 256 threads. Each thread scans B*8/256 elements (48 iters @ B=1536 vs 12,288 serial!).
; Writes compact eid_pairs[eid * 2048 + k] = (b << 3) | slot, uniq_eids[u], uniq_cnts[u], n_uniq_out[0]!
@lds_moe_hist = internal addrspace(3) global [256 x i32] undef, align 16

define amdgpu_kernel void @moe_group_compact_w32(
    ptr addrspace(1) noalias readonly %exp_ids_all, ; [B * 8]
    ptr addrspace(1) noalias writeonly %uniq_eids,  ; [256]
    ptr addrspace(1) noalias writeonly %uniq_cnts,  ; [256]
    ptr addrspace(1) noalias writeonly %eid_pairs,  ; [256 * 2048] i32
    ptr addrspace(1) noalias writeonly %n_uniq_out, ; [1]
    i32 %B) #2 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x() ; 0..255
  %ph_t = getelementptr inbounds [256 x i32], ptr addrspace(3) @lds_moe_hist, i32 0, i32 %tid
  store i32 0, ptr addrspace(3) %ph_t, align 4
  %is0  = icmp eq i32 %tid, 0
  br i1 %is0, label %init0, label %sync0

init0:
  store i32 0, ptr addrspace(3) @lds_moe_cnt, align 4
  br label %sync0

sync0:
  call void @wg_barrier()
  %tot  = shl i32 %B, 3 ; B * 8
  br label %scan

scan:
  %i  = phi i32 [ %tid, %sync0 ], [ %i_n, %snext ]
  %ci = icmp ult i32 %i, %tot
  br i1 %ci, label %sbody, label %sync_hist

sbody:
  %i64  = zext i32 %i to i64
  %pe   = getelementptr inbounds i32, ptr addrspace(1) %exp_ids_all, i64 %i64
  %v    = load i32, ptr addrspace(1) %pe, align 4
  %v_ok = icmp ult i32 %v, 256
  br i1 %v_ok, label %scatter, label %snext

scatter:
  %phv  = getelementptr inbounds [256 x i32], ptr addrspace(3) @lds_moe_hist, i32 0, i32 %v
  %pos  = atomicrmw add ptr addrspace(3) %phv, i32 1 monotonic
  %v64  = zext i32 %v to i64
  %erow = shl i64 %v64, 13 ; v * 8192
  %p64  = zext i32 %pos to i64
  %po   = add i64 %erow, %p64
  %pp   = getelementptr inbounds i32, ptr addrspace(1) %eid_pairs, i64 %po
  store i32 %i, ptr addrspace(1) %pp, align 4
  br label %snext

snext:
  %i_n = add i32 %i, 256
  br label %scan

sync_hist:
  call void @wg_barrier()
  %cnt = load i32, ptr addrspace(3) %ph_t, align 4
  %act = icmp ne i32 %cnt, 0
  br i1 %act, label %emit, label %sync1

emit:
  %c127  = add nuw i32 %cnt, 127
  %ntil  = lshr i32 %c127, 7
  %u0    = atomicrmw add ptr addrspace(3) @lds_moe_cnt, i32 %ntil monotonic
  br label %emit_lp
emit_lp:
  %et    = phi i32 [ 0, %emit ], [ %et_n, %emit_lp ]
  %tb    = shl nuw i32 %et, 7
  %rem   = sub nuw i32 %cnt, %tb
  %gt128 = icmp ugt i32 %rem, 128
  %ct    = select i1 %gt128, i32 128, i32 %rem
  %tb8   = shl nuw i32 %tb, 8
  %pk    = or i32 %tb8, %tid
  %ui    = add nuw i32 %u0, %et
  %u64   = zext i32 %ui to i64
  %pu    = getelementptr inbounds i32, ptr addrspace(1) %uniq_eids, i64 %u64
  %pc    = getelementptr inbounds i32, ptr addrspace(1) %uniq_cnts, i64 %u64
  store i32 %pk, ptr addrspace(1) %pu, align 4
  store i32 %ct, ptr addrspace(1) %pc, align 4
  %et_n  = add nuw i32 %et, 1
  %ce    = icmp ult i32 %et_n, %ntil
  br i1 %ce, label %emit_lp, label %sync1

sync1:
  call void @wg_barrier()
  br i1 %is0, label %wr_cnt, label %exit

wr_cnt:
  %nu = load i32, ptr addrspace(3) @lds_moe_cnt, align 4
  store i32 %nu, ptr addrspace(1) %n_uniq_out, align 4
  br label %exit

exit:
  ret void
}

; ---------- 44. RDNA 3.5 INT8 WMMA Grouped MoE I4R128 GEMM (B <= 256, 118 TOPS Matrix Cores!) ----------
; Exact 3-op borrow-free nibble->int8 unpack: s = ((u & 0x0F0F0F0F) + 0x78787878) ^ 0x80808080!
define internal <4 x i32> @i4_lo_to_i8(<4 x i32> %raw) alwaysinline {
  %u = and <4 x i32> %raw, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %a = add <4 x i32> %u, <i32 2021161080, i32 2021161080, i32 2021161080, i32 2021161080>
  %s = xor <4 x i32> %a, <i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144>
  ret <4 x i32> %s
}

define internal <4 x i32> @i4_hi_to_i8(<4 x i32> %raw) alwaysinline {
  %r = lshr <4 x i32> %raw, <i32 4, i32 4, i32 4, i32 4>
  %u = and <4 x i32> %r, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %a = add <4 x i32> %u, <i32 2021161080, i32 2021161080, i32 2021161080, i32 2021161080>
  %s = xor <4 x i32> %a, <i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144>
  ret <4 x i32> %s
}

; Stage 8C: ZERO-LDS, ZERO-BARRIER 32-Token Register-Hoisted MoE INT8 WMMA (2x less W VRAM + 2x fewer SWAR unpacks, full wave occupancy!)
define internal <8 x float> @moe_wmma_q32_reg_acc(
    <8 x float> %fin, <4 x i32> %xa0, <4 x i32> %xa1, <4 x i32> %wb0, <4 x i32> %wb1,
    float %wd, ptr addrspace(1) %x_sc, i64 %qblk64, i64 %nqb64,
    i32 %xr0, i32 %xr1, i32 %xr2, i32 %xr3, i32 %xr4, i32 %xr5, i32 %xr6, i32 %xr7) alwaysinline {
  %a0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0, i1 true, <4 x i32> %wb0, <8 x i32> zeroinitializer, i1 false)
  %a1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1, i1 true, <4 x i32> %wb1, <8 x i32> %a0, i1 false)
  %df = sitofp <8 x i32> %a1 to <8 x float>

  %z0 = zext i32 %xr0 to i64
  %o0 = mul i64 %z0, %nqb64
  %i0 = add i64 %o0, %qblk64
  %p0 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %i0
  %s0 = load float, ptr addrspace(1) %p0, align 4

  %z1 = zext i32 %xr1 to i64
  %o1 = mul i64 %z1, %nqb64
  %i1 = add i64 %o1, %qblk64
  %p1 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %i1
  %s1 = load float, ptr addrspace(1) %p1, align 4

  %z2 = zext i32 %xr2 to i64
  %o2 = mul i64 %z2, %nqb64
  %i2 = add i64 %o2, %qblk64
  %p2 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %i2
  %s2 = load float, ptr addrspace(1) %p2, align 4

  %z3 = zext i32 %xr3 to i64
  %o3 = mul i64 %z3, %nqb64
  %i3 = add i64 %o3, %qblk64
  %p3 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %i3
  %s3 = load float, ptr addrspace(1) %p3, align 4

  %z4 = zext i32 %xr4 to i64
  %o4 = mul i64 %z4, %nqb64
  %i4 = add i64 %o4, %qblk64
  %p4 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %i4
  %s4 = load float, ptr addrspace(1) %p4, align 4

  %z5 = zext i32 %xr5 to i64
  %o5 = mul i64 %z5, %nqb64
  %i5 = add i64 %o5, %qblk64
  %p5 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %i5
  %s5 = load float, ptr addrspace(1) %p5, align 4

  %z6 = zext i32 %xr6 to i64
  %o6 = mul i64 %z6, %nqb64
  %i6 = add i64 %o6, %qblk64
  %p6 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %i6
  %s6 = load float, ptr addrspace(1) %p6, align 4

  %z7 = zext i32 %xr7 to i64
  %o7 = mul i64 %z7, %nqb64
  %i7 = add i64 %o7, %qblk64
  %p7 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %i7
  %s7 = load float, ptr addrspace(1) %p7, align 4

  %sv0 = insertelement <8 x float> undef, float %s0, i32 0
  %sv1 = insertelement <8 x float> %sv0,  float %s1, i32 1
  %sv2 = insertelement <8 x float> %sv1,  float %s2, i32 2
  %sv3 = insertelement <8 x float> %sv2,  float %s3, i32 3
  %sv4 = insertelement <8 x float> %sv3,  float %s4, i32 4
  %sv5 = insertelement <8 x float> %sv4,  float %s5, i32 5
  %sv6 = insertelement <8 x float> %sv5,  float %s6, i32 6
  %sv7 = insertelement <8 x float> %sv6,  float %s7, i32 7

  %wd0 = insertelement <8 x float> undef, float %wd, i32 0
  %wdv = shufflevector <8 x float> %wd0, <8 x float> undef, <8 x i32> zeroinitializer
  %scv = fmul <8 x float> %sv7, %wdv
  %prd = fmul <8 x float> %df, %scv
  %res = fadd <8 x float> %fin, %prd
  ret <8 x float> %res
}

define internal void @moe_wmma_store16_ep_mode(
    <8 x float> %acc, ptr addrspace(1) %y_batch, ptr addrspace(1) %ep_ptr,
    i32 %t_off, i32 %half, i32 %cnt, i64 %nr64, i64 %N64, i1 %as_bf16) alwaysinline {
entry:
  br label %sloop
sloop:
  %e  = phi i32 [ 0, %entry ], [ %e_n, %snext ]
  %ce = icmp ult i32 %e, 8
  br i1 %ce, label %sbody, label %sdone
sbody:
  %e2  = shl i32 %e, 1
  %m0  = add i32 %t_off, %e2
  %mr  = add i32 %m0, %half
  %ok  = icmp ult i32 %mr, %cnt
  br i1 %ok, label %sst, label %snext
sst:
  %mr64 = zext i32 %mr to i64
  %ppr  = getelementptr inbounds i32, ptr addrspace(1) %ep_ptr, i64 %mr64
  %pr   = load i32, ptr addrspace(1) %ppr, align 4
  %prz  = zext i32 %pr to i64
  %ym   = mul i64 %prz, %N64
  %yo   = add i64 %ym, %nr64
  %v    = extractelement <8 x float> %acc, i32 %e
  br i1 %as_bf16, label %st_bf16, label %st_f32
st_bf16:
  %vi   = bitcast float %v to i32
  %vl   = lshr i32 %vi, 16
  %vr   = and i32 %vl, 1
  %va0  = add i32 %vi, 32767
  %va1  = add i32 %va0, %vr
  %vh32 = lshr i32 %va1, 16
  %vh16 = trunc i32 %vh32 to i16
  %pyb  = getelementptr inbounds i16, ptr addrspace(1) %y_batch, i64 %yo
  store i16 %vh16, ptr addrspace(1) %pyb, align 2
  br label %snext
st_f32:
  %py   = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %yo
  store float %v, ptr addrspace(1) %py, align 4
  br label %snext
snext:
  %e_n = add i32 %e, 1
  br label %sloop
sdone:
  ret void
}

define internal void @moe_wmma_store16_ep(
    <8 x float> %acc, ptr addrspace(1) %y_batch, ptr addrspace(1) %ep_ptr,
    i32 %t_off, i32 %half, i32 %cnt, i64 %nr64, i64 %N64) alwaysinline {
  call void @moe_wmma_store16_ep_mode(<8 x float> %acc, ptr addrspace(1) %y_batch, ptr addrspace(1) %ep_ptr, i32 %t_off, i32 %half, i32 %cnt, i64 %nr64, i64 %N64, i1 false)
  ret void
}



; ---------- 45. Fused B-Token GDN Conv1d Ring Kernel (1 dispatch for B<=8 speculative verify!) ----------
; ---------- P1 (v2.8.0): Zero-VRAM Sparse Strided 9-Slot Ring Checkpoint Helper (B = 1..32!) ----------
; Returns ring slot [0..8] for step bn = 1..B, or -1 to skip VRAM write when B > 8.
;   B <= 8 : exact (slot_in + bn) % 9 for all bn = 1..B (100% unchanged, full DDTree branch_split!).
;   B in 9..32 : s = (B + 7) >> 3 in {2,3,4}.
;     bn == 1 -> k = 1 (0-cost instant miss rollback!)
;     bn == B -> k = 8 (0-cost instant full-accept!)
;     bn % s == 0 && 2 <= bn/s <= 7 -> k = bn / s (never overwrites slot_in, 0 collisions!)
define internal i32 @ring9_ckpt_slot(i32 %slot_in, i32 %bn, i32 %B) alwaysinline {
entry:
  %le8 = icmp ule i32 %B, 8
  br i1 %le8, label %ret_k, label %sparse
sparse:
  %is1 = icmp eq i32 %bn, 1
  br i1 %is1, label %ret_k, label %chk_end
chk_end:
  %isB = icmp eq i32 %bn, %B
  br i1 %isB, label %ret_8, label %chk_mid
chk_mid:
  %bp7 = add i32 %B, 7
  %s   = lshr i32 %bp7, 3
  %rem = urem i32 %bn, %s
  %z   = icmp eq i32 %rem, 0
  br i1 %z, label %chk_q, label %skip
chk_q:
  %q   = udiv i32 %bn, %s
  %ge2 = icmp uge i32 %q, 2
  %le7 = icmp ule i32 %q, 7
  %ok  = and i1 %ge2, %le7
  br i1 %ok, label %ret_q, label %skip
ret_8:
  br label %ret_k
ret_q:
  br label %ret_k
ret_k:
  %k   = phi i32 [ %bn, %entry ], [ 1, %sparse ], [ 8, %ret_8 ], [ %q, %ret_q ]
  %sr0 = add i32 %slot_in, %k
  %sr9 = urem i32 %sr0, 9
  ret i32 %sr9
skip:
  ret i32 -1
}

; conv_ring_base = gdn_conv_ring[il][0], slot_stride_f32 = (conv_b + ssm_b) / 4 = 286720 floats!
define amdgpu_kernel void @gdn_conv_ring_w32(
    ptr addrspace(1) noalias readonly %qkv_in,  ; [B, 12288]
    ptr addrspace(1) %conv_ring_all,            ; [max_sess, 9] or [9] interleaved [conv, ssm] ring
    ptr addrspace(1) noalias readonly %conv_w,  ; [8192, 4]
    ptr addrspace(1) noalias writeonly %qkv_out,; [B, 8192]
    ptr addrspace(1) noalias readonly %cb_meta,
    i32 %slot_in_arg,
    i32 %B_arg,
    i32 %branch_split_arg) #2 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %a     = lshr i32 %gid, 5
  %lgid  = and i32 %gid, 31
  %g256  = shl i32 %lgid, 8
  %ch    = add i32 %tid, %g256
  %ch64  = zext i32 %ch to i64
  %st_off = mul i64 %ch64, 3
  %is_cb = icmp ne ptr addrspace(1) %cb_meta, null
  br i1 %is_cb, label %ld_cb, label %ld_sg
ld_cb:
  %a64   = zext i32 %a to i64
  %i_sid = add i64 %a64, 128
  %i_off = add i64 %a64, 136
  %i_bs  = add i64 %a64, 144
  %i_sl  = add i64 %a64, 152
  %psid  = getelementptr inbounds i32, ptr addrspace(1) %cb_meta, i64 %i_sid
  %poff  = getelementptr inbounds i32, ptr addrspace(1) %cb_meta, i64 %i_off
  %pbs   = getelementptr inbounds i32, ptr addrspace(1) %cb_meta, i64 %i_bs
  %psl   = getelementptr inbounds i32, ptr addrspace(1) %cb_meta, i64 %i_sl
  %sid   = load i32, ptr addrspace(1) %psid, align 4
  %toff_c = load i32, ptr addrspace(1) %poff, align 4
  %B_c   = load i32, ptr addrspace(1) %pbs, align 4
  %sl_c  = load i32, ptr addrspace(1) %psl, align 4
  %sid64 = zext i32 %sid to i64
  %so_s  = mul i64 %sid64, 2580480
  %rb_c  = getelementptr inbounds float, ptr addrspace(1) %conv_ring_all, i64 %so_s
  br label %meta_ok
ld_sg:
  br label %meta_ok
meta_ok:
  %conv_ring_base = phi ptr addrspace(1) [ %rb_c, %ld_cb ], [ %conv_ring_all, %ld_sg ]
  %toff           = phi i32 [ %toff_c, %ld_cb ], [ 0, %ld_sg ]
  %B              = phi i32 [ %B_c, %ld_cb ], [ %B_arg, %ld_sg ]
  %slot_in        = phi i32 [ %sl_c, %ld_cb ], [ %slot_in_arg, %ld_sg ]
  %branch_split   = phi i32 [ 0, %ld_cb ], [ %branch_split_arg, %ld_sg ]

  %si64  = zext i32 %slot_in to i64
  %sio   = mul i64 %si64, 286720
  %p0_b  = add i64 %sio, %st_off
  %ps0   = getelementptr inbounds float, ptr addrspace(1) %conv_ring_base, i64 %p0_b
  %ps1   = getelementptr inbounds float, ptr addrspace(1) %ps0, i64 1
  %ps2   = getelementptr inbounds float, ptr addrspace(1) %ps0, i64 2
  %x0_0  = load float, ptr addrspace(1) %ps0, align 4
  %x1_0  = load float, ptr addrspace(1) %ps1, align 4
  %x2_0  = load float, ptr addrspace(1) %ps2, align 4

  %w_off = shl i64 %ch64, 2
  %pw    = getelementptr inbounds float, ptr addrspace(1) %conv_w, i64 %w_off
  %w4    = load <4 x float>, ptr addrspace(1) %pw, align 16
  %w0    = extractelement <4 x float> %w4, i32 0
  %w1    = extractelement <4 x float> %w4, i32 1
  %w2    = extractelement <4 x float> %w4, i32 2
  %w3    = extractelement <4 x float> %w4, i32 3
  %bs_on = icmp ne i32 %branch_split, 0
  %s1_0  = add i32 %slot_in, 1
  %s1_9  = urem i32 %s1_0, 9
  %s1_64 = zext i32 %s1_9 to i64
  %s1_o  = mul i64 %s1_64, 286720
  %r1_b  = add i64 %s1_o, %st_off
  br label %bloop

bloop:
  %b   = phi i32 [ 0, %meta_ok ], [ %bn, %bnext ]
  %x0p = phi float [ %x0_0, %meta_ok ], [ %x1, %bnext ]
  %x1p = phi float [ %x1_0, %meta_ok ], [ %x2, %bnext ]
  %x2p = phi float [ %x2_0, %meta_ok ], [ %x3, %bnext ]
  %cb  = icmp ult i32 %b, %B
  br i1 %cb, label %bchk, label %done

bchk:
  %eq_bs = icmp eq i32 %b, %branch_split
  %do_rs = and i1 %bs_on, %eq_bs
  br i1 %do_rs, label %brst, label %bbody

brst:
  %pr0 = getelementptr inbounds float, ptr addrspace(1) %conv_ring_base, i64 %r1_b
  %pr1 = getelementptr inbounds float, ptr addrspace(1) %pr0, i64 1
  %pr2 = getelementptr inbounds float, ptr addrspace(1) %pr0, i64 2
  %rx0 = load float, ptr addrspace(1) %pr0, align 4
  %rx1 = load float, ptr addrspace(1) %pr1, align 4
  %rx2 = load float, ptr addrspace(1) %pr2, align 4
  br label %bbody

bbody:
  %x0   = phi float [ %x0p, %bchk ], [ %rx0, %brst ]
  %x1   = phi float [ %x1p, %bchk ], [ %rx1, %brst ]
  %x2   = phi float [ %x2p, %bchk ], [ %rx2, %brst ]
  %gb   = add i32 %toff, %b
  %b64  = zext i32 %gb to i64
  %bi12 = mul i64 %b64, 12288
  %ioff = add i64 %bi12, %ch64
  %pi   = getelementptr inbounds float, ptr addrspace(1) %qkv_in, i64 %ioff
  %x3   = load float, ptr addrspace(1) %pi, align 4

  %a0   = fmul float %x0, %w0
  %a1   = call float @llvm.fma.f32(float %x1, float %w1, float %a0)
  %a2   = call float @llvm.fma.f32(float %x2, float %w2, float %a1)
  %a3   = call float @llvm.fma.f32(float %x3, float %w3, float %a2)
  %y    = call float @silu_f32(float %a3)

  %bo8  = shl i64 %b64, 13
  %ooff = add i64 %bo8, %ch64
  %po   = getelementptr inbounds float, ptr addrspace(1) %qkv_out, i64 %ooff
  store float %y, ptr addrspace(1) %po, align 4

  ; Store shifted [x1, x2, x3] to ring slot via @ring9_ckpt_slot (exact for B<=8, strided for B=9..32!)
  %bn   = add i32 %b, 1
  %sr9  = call i32 @ring9_ckpt_slot(i32 %slot_in, i32 %bn, i32 %B)
  %do_w = icmp sge i32 %sr9, 0
  br i1 %do_w, label %wr_st, label %bnext

wr_st:
  %sr64 = zext i32 %sr9 to i64
  %sro  = mul i64 %sr64, 286720
  %wob  = add i64 %sro, %st_off
  %pw0  = getelementptr inbounds float, ptr addrspace(1) %conv_ring_base, i64 %wob
  %pw1  = getelementptr inbounds float, ptr addrspace(1) %pw0, i64 1
  %pw2  = getelementptr inbounds float, ptr addrspace(1) %pw0, i64 2
  store float %x1, ptr addrspace(1) %pw0, align 4
  store float %x2, ptr addrspace(1) %pw1, align 4
  store float %x3, ptr addrspace(1) %pw2, align 4
  br label %bnext

bnext:
  br label %bloop

done:
  ret void
}

; ---------- 46. Fused In-Register B-Token GDN Delta Ring Kernel (0 intermediate state reads!) ----------
; ssm_ring_base = gdn_ssm_ring[il][0], slot_stride_i16 = (conv_b + ssm_b) / 2 = 573440 i16s!
; Loads S ONCE from slot_in into 16 FP32 VGPRs, writes BF16 snapshot to (slot_in + b + 1) % 9 after each step!
define amdgpu_kernel void @gdn_delta_ring_w32(
    ptr addrspace(1) noalias readonly %qkv_silu,  ; [B, 8192]
    ptr addrspace(1) noalias readonly %ba_64,     ; [B, 64]
    ptr addrspace(1) noalias readonly %ssm_dt,    ; [32]
    ptr addrspace(1) noalias readonly %ssm_a,     ; [32]
    ptr addrspace(1) %ssm_ring_in,                ; 9-slot ring (or [max_sess, 9] when cb_meta != NULL)
    ptr addrspace(1) noalias writeonly %gdn_out,  ; [B, 4096]
    ptr addrspace(1) noalias readonly %cb_meta,   ; NULL = single-session, non-NULL = cbatch
    i32 %slot_in_arg,
    i32 %B_arg,
    float %eps,
    i32 %branch_split_arg) #6 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x() ; 0..1023 (or S*1024-1 in cbatch)
  %lgid = and i32 %gid, 1023
  %h    = lshr i32 %lgid, 5
  %rg   = and i32 %lgid, 31
  %j0   = shl i32 %rg, 2
  %l4   = shl i32 %lane, 2
  %is_cb = icmp ne ptr addrspace(1) %cb_meta, null
  br i1 %is_cb, label %cb_ld, label %ss_ld

cb_ld:
  %a     = lshr i32 %gid, 10
  %a64   = zext i32 %a to i64
  %i_sid = add i64 %a64, 128
  %i_off = add i64 %a64, 136
  %i_bs  = add i64 %a64, 144
  %i_sl  = add i64 %a64, 152
  %psid  = getelementptr inbounds i32, ptr addrspace(1) %cb_meta, i64 %i_sid
  %poff  = getelementptr inbounds i32, ptr addrspace(1) %cb_meta, i64 %i_off
  %pbs   = getelementptr inbounds i32, ptr addrspace(1) %cb_meta, i64 %i_bs
  %psl   = getelementptr inbounds i32, ptr addrspace(1) %cb_meta, i64 %i_sl
  %sid   = load i32, ptr addrspace(1) %psid, align 4
  %cb_to = load i32, ptr addrspace(1) %poff, align 4
  %cb_B  = load i32, ptr addrspace(1) %pbs,  align 4
  %cb_sl = load i32, ptr addrspace(1) %psl,  align 4
  %sid64 = zext i32 %sid to i64
  %so_s  = mul i64 %sid64, 5160960
  %rb_cb = getelementptr inbounds i16, ptr addrspace(1) %ssm_ring_in, i64 %so_s
  br label %setup_r

ss_ld:
  br label %setup_r

setup_r:
  %ssm_ring_base = phi ptr addrspace(1) [ %rb_cb, %cb_ld ], [ %ssm_ring_in, %ss_ld ]
  %toff          = phi i32 [ %cb_to, %cb_ld ], [ 0, %ss_ld ]
  %B             = phi i32 [ %cb_B,  %cb_ld ], [ %B_arg, %ss_ld ]
  %slot_in       = phi i32 [ %cb_sl, %cb_ld ], [ %slot_in_arg, %ss_ld ]
  %branch_split  = phi i32 [ 0,      %cb_ld ], [ %branch_split_arg, %ss_ld ]

  %h64  = zext i32 %h to i64
  %pdt  = getelementptr inbounds float, ptr addrspace(1) %ssm_dt, i64 %h64
  %psa  = getelementptr inbounds float, ptr addrspace(1) %ssm_a,  i64 %h64
  %dt_v = load float, ptr addrspace(1) %pdt, align 4
  %sa_v = load float, ptr addrspace(1) %psa, align 4

  %h16k  = shl i64 %h64, 14
  %j0_64 = zext i32 %j0 to i64
  %j128  = shl i64 %j0_64, 7
  %l4_64 = zext i32 %l4 to i64
  %so0_a = add i64 %h16k, %j128
  %so0   = add i64 %so0_a, %l4_64

  %si64  = zext i32 %slot_in to i64
  %sio   = mul i64 %si64, 573440
  %r0_o  = add i64 %sio, %so0
  %pi0   = getelementptr inbounds i16, ptr addrspace(1) %ssm_ring_base, i64 %r0_o
  %pi1   = getelementptr inbounds i16, ptr addrspace(1) %pi0, i64 128
  %pi2   = getelementptr inbounds i16, ptr addrspace(1) %pi0, i64 256
  %pi3   = getelementptr inbounds i16, ptr addrspace(1) %pi0, i64 384

  %bf0 = load <4 x i16>, ptr addrspace(1) %pi0, align 8
  %bf1 = load <4 x i16>, ptr addrspace(1) %pi1, align 8
  %bf2 = load <4 x i16>, ptr addrspace(1) %pi2, align 8
  %bf3 = load <4 x i16>, ptr addrspace(1) %pi3, align 8
  %s0_init = call <4 x float> @bf16x4_to_f32x4(<4 x i16> %bf0)
  %s1_init = call <4 x float> @bf16x4_to_f32x4(<4 x i16> %bf1)
  %s2_init = call <4 x float> @bf16x4_to_f32x4(<4 x i16> %bf2)
  %s3_init = call <4 x float> @bf16x4_to_f32x4(<4 x i16> %bf3)

  %hqk    = and i32 %h, 15
  %hqk128 = shl i32 %hqk, 7
  %q_base = add i32 %hqk128, %l4
  %k_base = add i32 %q_base, 2048
  %q_b64  = zext i32 %q_base to i64
  %k_b64  = zext i32 %k_base to i64

  %h128   = shl i64 %h64, 7
  %hj0    = add i64 %h128, %j0_64
  %v_b64  = add i64 %hj0, 4096
  %a_h64  = add i64 %h64, 32
  %is_l0  = icmp eq i32 %lane, 0
  %bs_on  = icmp ne i32 %branch_split, 0
  %s1_0   = add i32 %slot_in, 1
  %s1_9   = urem i32 %s1_0, 9
  %s1_64  = zext i32 %s1_9 to i64
  %s1_o   = mul i64 %s1_64, 573440
  %r1_o   = add i64 %s1_o, %so0
  br label %bloop

bloop:
  %b   = phi i32 [ 0, %setup_r ], [ %bn, %bnext ]
  %s0p = phi <4 x float> [ %s0_init, %setup_r ], [ %s0_n, %bnext ]
  %s1p = phi <4 x float> [ %s1_init, %setup_r ], [ %s1_n, %bnext ]
  %s2p = phi <4 x float> [ %s2_init, %setup_r ], [ %s2_n, %bnext ]
  %s3p = phi <4 x float> [ %s3_init, %setup_r ], [ %s3_n, %bnext ]
  %cb  = icmp ult i32 %b, %B
  br i1 %cb, label %bchk, label %done

bchk:
  %eq_bs = icmp eq i32 %b, %branch_split
  %do_rs = and i1 %bs_on, %eq_bs
  br i1 %do_rs, label %brst, label %bbody

brst:
  %br0  = getelementptr inbounds i16, ptr addrspace(1) %ssm_ring_base, i64 %r1_o
  %br1  = getelementptr inbounds i16, ptr addrspace(1) %br0, i64 128
  %br2  = getelementptr inbounds i16, ptr addrspace(1) %br0, i64 256
  %br3  = getelementptr inbounds i16, ptr addrspace(1) %br0, i64 384
  %rb0  = load <4 x i16>, ptr addrspace(1) %br0, align 8
  %rb1  = load <4 x i16>, ptr addrspace(1) %br1, align 8
  %rb2  = load <4 x i16>, ptr addrspace(1) %br2, align 8
  %rb3  = load <4 x i16>, ptr addrspace(1) %br3, align 8
  %rs0  = call <4 x float> @bf16x4_to_f32x4(<4 x i16> %rb0)
  %rs1  = call <4 x float> @bf16x4_to_f32x4(<4 x i16> %rb1)
  %rs2  = call <4 x float> @bf16x4_to_f32x4(<4 x i16> %rb2)
  %rs3  = call <4 x float> @bf16x4_to_f32x4(<4 x i16> %rb3)
  br label %bbody

bbody:
  %s0 = phi <4 x float> [ %s0p, %bchk ], [ %rs0, %brst ]
  %s1 = phi <4 x float> [ %s1p, %bchk ], [ %rs1, %brst ]
  %s2 = phi <4 x float> [ %s2p, %bchk ], [ %rs2, %brst ]
  %s3 = phi <4 x float> [ %s3p, %bchk ], [ %rs3, %brst ]
  %gb   = add i32 %toff, %b
  %b64  = zext i32 %gb to i64
  %b8k  = shl i64 %b64, 13
  %b64o = shl i64 %b64, 6
  %b4k  = shl i64 %b64, 12

  %qoff = add i64 %b8k, %q_b64
  %koff = add i64 %b8k, %k_b64
  %pq   = getelementptr inbounds float, ptr addrspace(1) %qkv_silu, i64 %qoff
  %pk   = getelementptr inbounds float, ptr addrspace(1) %qkv_silu, i64 %koff
  %qv   = load <4 x float>, ptr addrspace(1) %pq, align 16
  %kv   = load <4 x float>, ptr addrspace(1) %pk, align 16

  %q2l   = call float @dot4_f32(<4 x float> %qv, <4 x float> %qv)
  %q2tot = call float @w32_sum(float %q2l)
  %q2e   = call float @llvm.maxnum.f32(float %q2tot, float %eps)
  %qinv0 = call float @llvm.sqrt.f32(float %q2e)
  %qinv  = fdiv float 0x3FB6A09E60000000, %qinv0
  %qi0   = insertelement <4 x float> undef, float %qinv, i32 0
  %qis   = shufflevector <4 x float> %qi0, <4 x float> undef, <4 x i32> zeroinitializer
  %qn    = fmul <4 x float> %qv, %qis

  %k2l   = call float @dot4_f32(<4 x float> %kv, <4 x float> %kv)
  %k2tot = call float @w32_sum(float %k2l)
  %k2e   = call float @llvm.maxnum.f32(float %k2tot, float %eps)
  %kinv0 = call float @llvm.sqrt.f32(float %k2e)
  %kinv  = call float @llvm.amdgcn.rcp.f32(float %kinv0)
  %ki0   = insertelement <4 x float> undef, float %kinv, i32 0
  %kis   = shufflevector <4 x float> %ki0, <4 x float> undef, <4 x i32> zeroinitializer
  %kn    = fmul <4 x float> %kv, %kis

  %bo_h  = add i64 %b64o, %h64
  %ao_h  = add i64 %b64o, %a_h64
  %pb_h  = getelementptr inbounds float, ptr addrspace(1) %ba_64, i64 %bo_h
  %pa_h  = getelementptr inbounds float, ptr addrspace(1) %ba_64, i64 %ao_h
  %b_raw = load float, ptr addrspace(1) %pb_h, align 4
  %a_raw = load float, ptr addrspace(1) %pa_h, align 4
  %beta  = call float @sigmoid_f32(float %b_raw)
  %ab    = fadd float %a_raw, %dt_v
  %ab_big = fcmp ogt float %ab, 20.0
  %ab_exp = call float @fast_exp(float %ab)
  %ab_1p  = fadd float 1.0, %ab_exp
  %ab_sp0 = call float @fast_log(float %ab_1p)
  %ab_sp  = select i1 %ab_big, float %ab, float %ab_sp0
  %g_val  = fmul float %ab_sp, %sa_v
  %decay  = call float @fast_exp(float %g_val)
  %dec0   = insertelement <4 x float> undef, float %decay, i32 0
  %decs   = shufflevector <4 x float> %dec0, <4 x float> undef, <4 x i32> zeroinitializer

  %voff = add i64 %b8k, %v_b64
  %pv4  = getelementptr inbounds float, ptr addrspace(1) %qkv_silu, i64 %voff
  %vv4  = load <4 x float>, ptr addrspace(1) %pv4, align 16
  %v0   = extractelement <4 x float> %vv4, i32 0
  %v1   = extractelement <4 x float> %vv4, i32 1
  %v2   = extractelement <4 x float> %vv4, i32 2
  %v3   = extractelement <4 x float> %vv4, i32 3

  %sd0  = fmul <4 x float> %s0, %decs
  %sk0  = call float @dot4_f32(<4 x float> %sd0, <4 x float> %kn)
  %pr0  = call float @w32_sum(float %sk0)
  %df0  = fsub float %v0, %pr0
  %dl0  = fmul float %df0, %beta
  %dl0v = insertelement <4 x float> undef, float %dl0, i32 0
  %dl0s = shufflevector <4 x float> %dl0v, <4 x float> undef, <4 x i32> zeroinitializer
  %dk0  = fmul <4 x float> %dl0s, %kn
  %s0_n = fadd <4 x float> %sd0, %dk0
  %sq0  = call float @dot4_f32(<4 x float> %s0_n, <4 x float> %qn)
  %o0   = call float @w32_sum(float %sq0)

  %sd1  = fmul <4 x float> %s1, %decs
  %sk1  = call float @dot4_f32(<4 x float> %sd1, <4 x float> %kn)
  %pr1  = call float @w32_sum(float %sk1)
  %df1  = fsub float %v1, %pr1
  %dl1  = fmul float %df1, %beta
  %dl1v = insertelement <4 x float> undef, float %dl1, i32 0
  %dl1s = shufflevector <4 x float> %dl1v, <4 x float> undef, <4 x i32> zeroinitializer
  %dk1  = fmul <4 x float> %dl1s, %kn
  %s1_n = fadd <4 x float> %sd1, %dk1
  %sq1  = call float @dot4_f32(<4 x float> %s1_n, <4 x float> %qn)
  %o1   = call float @w32_sum(float %sq1)

  %sd2  = fmul <4 x float> %s2, %decs
  %sk2  = call float @dot4_f32(<4 x float> %sd2, <4 x float> %kn)
  %pr2  = call float @w32_sum(float %sk2)
  %df2  = fsub float %v2, %pr2
  %dl2  = fmul float %df2, %beta
  %dl2v = insertelement <4 x float> undef, float %dl2, i32 0
  %dl2s = shufflevector <4 x float> %dl2v, <4 x float> undef, <4 x i32> zeroinitializer
  %dk2  = fmul <4 x float> %dl2s, %kn
  %s2_n = fadd <4 x float> %sd2, %dk2
  %sq2  = call float @dot4_f32(<4 x float> %s2_n, <4 x float> %qn)
  %o2   = call float @w32_sum(float %sq2)

  %sd3  = fmul <4 x float> %s3, %decs
  %sk3  = call float @dot4_f32(<4 x float> %sd3, <4 x float> %kn)
  %pr3  = call float @w32_sum(float %sk3)
  %df3  = fsub float %v3, %pr3
  %dl3  = fmul float %df3, %beta
  %dl3v = insertelement <4 x float> undef, float %dl3, i32 0
  %dl3s = shufflevector <4 x float> %dl3v, <4 x float> undef, <4 x i32> zeroinitializer
  %dk3  = fmul <4 x float> %dl3s, %kn
  %s3_n = fadd <4 x float> %sd3, %dk3
  %sq3  = call float @dot4_f32(<4 x float> %s3_n, <4 x float> %qn)
  %o3   = call float @w32_sum(float %sq3)

  ; Write BF16 rollback snapshot via @ring9_ckpt_slot (exact for B<=8, strided for B=9..32 -> 2-4x less ring write BW!)
  %bn   = add i32 %b, 1
  %sr9  = call i32 @ring9_ckpt_slot(i32 %slot_in, i32 %bn, i32 %B)
  %do_w = icmp sge i32 %sr9, 0
  br i1 %do_w, label %wr_st, label %chk_out

wr_st:
  %sr64 = zext i32 %sr9 to i64
  %sro  = mul i64 %sr64, 573440
  %wo0  = add i64 %sro, %so0
  %po0  = getelementptr inbounds i16, ptr addrspace(1) %ssm_ring_base, i64 %wo0
  %po1  = getelementptr inbounds i16, ptr addrspace(1) %po0, i64 128
  %po2  = getelementptr inbounds i16, ptr addrspace(1) %po0, i64 256
  %po3  = getelementptr inbounds i16, ptr addrspace(1) %po0, i64 384
  %ob0  = call <4 x i16> @f32x4_to_bf16x4(<4 x float> %s0_n)
  %ob1  = call <4 x i16> @f32x4_to_bf16x4(<4 x float> %s1_n)
  %ob2  = call <4 x i16> @f32x4_to_bf16x4(<4 x float> %s2_n)
  %ob3  = call <4 x i16> @f32x4_to_bf16x4(<4 x float> %s3_n)
  store <4 x i16> %ob0, ptr addrspace(1) %po0, align 8
  store <4 x i16> %ob1, ptr addrspace(1) %po1, align 8
  store <4 x i16> %ob2, ptr addrspace(1) %po2, align 8
  store <4 x i16> %ob3, ptr addrspace(1) %po3, align 8
  br label %chk_out

chk_out:
  br i1 %is_l0, label %wr_out, label %bnext

wr_out:
  %ov0  = insertelement <4 x float> undef, float %o0, i32 0
  %ov1  = insertelement <4 x float> %ov0,  float %o1, i32 1
  %ov2  = insertelement <4 x float> %ov1,  float %o2, i32 2
  %ov3  = insertelement <4 x float> %ov2,  float %o3, i32 3
  %ooff = add i64 %b4k, %hj0
  %pout = getelementptr inbounds float, ptr addrspace(1) %gdn_out, i64 %ooff
  store <4 x float> %ov3, ptr addrspace(1) %pout, align 16
  br label %bnext

bnext:
  br label %bloop

done:
  ret void
}


; ---------- 44. GPU DFlash2 Top-16 Extraction (Eliminates 2.75 MB D2H copy + CPU scan!) ----------
; Stage 1: Grid = (n_prop * 32) * 32, WG = 32 (32 Wave32s per slot -> 224 waves across 40 CUs!).
; Each wave scans V/32 logits, keeps its own top-2 (val, idx) per lane, reduces via 2 rounds of w32 max -> writes top-2/block (64 cands/slot)!
; Stage 2: Grid = n_prop * 32, WG = 32. Loads 64 cands (2 per lane) and extracts exact global Top-16 (896 B total)!
define amdgpu_kernel void @df_topk_s1_w32(
    ptr addrspace(1) noalias readonly %logits,   ; [n_prop, V]
    ptr addrspace(1) noalias writeonly %out_val, ; [n_prop, 64]
    ptr addrspace(1) noalias writeonly %out_idx, ; [n_prop, 64]
    i32 %V) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x() ; 0..31
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x() ; 0..(n_prop*32 - 1)
  %slot = lshr i32 %gid, 5
  %blk  = and i32 %gid, 31

  %slot64 = zext i32 %slot to i64
  %V64    = zext i32 %V to i64
  %base   = mul i64 %slot64, %V64
  %row    = getelementptr inbounds float, ptr addrspace(1) %logits, i64 %base

  %chunk0 = add i32 %V, 31
  %chunk  = lshr i32 %chunk0, 5
  %start  = mul i32 %blk, %chunk
  %end0   = add i32 %start, %chunk
  %lt     = icmp ult i32 %end0, %V
  %end    = select i1 %lt, i32 %end0, i32 %V
  %i0     = add i32 %start, %lane
  br label %scan

scan:
  %i   = phi i32 [ %i0, %entry ], [ %i_n, %scan_body ]
  %v0  = phi float [ 0xFFF0000000000000, %entry ], [ %v0_n, %scan_body ]
  %k0  = phi i32   [ 0, %entry ],                  [ %k0_n, %scan_body ]
  %v1  = phi float [ 0xFFF0000000000000, %entry ], [ %v1_n, %scan_body ]
  %k1  = phi i32   [ 0, %entry ],                  [ %k1_n, %scan_body ]
  %cs  = icmp ult i32 %i, %end
  br i1 %cs, label %scan_body, label %reduce

scan_body:
  %i64  = zext i32 %i to i64
  %p    = getelementptr inbounds float, ptr addrspace(1) %row, i64 %i64
  %x    = load float, ptr addrspace(1) %p, align 4
  %gt0  = fcmp ogt float %x, %v0
  %gt1  = fcmp ogt float %x, %v1
  %v1_a = select i1 %gt1, float %x, float %v1
  %k1_a = select i1 %gt1, i32 %i, i32 %k1
  %v0_n = select i1 %gt0, float %x, float %v0
  %k0_n = select i1 %gt0, i32 %i, i32 %k0
  %v1_n = select i1 %gt0, float %v0, float %v1_a
  %k1_n = select i1 %gt0, i32 %k0, i32 %k1_a
  %i_n  = add i32 %i, 32
  br label %scan

reduce:
  ; Round 0: global max across 32 lanes
  %mx0   = call float @w32_max(float %v0)
  %eq0   = fcmp oeq float %v0, %mx0
  %bal0  = call i32 @llvm.amdgcn.ballot.i32(i1 %eq0)
  %win0  = call i32 @llvm.cttz.i32(i32 %bal0, i1 true)
  %isw0  = icmp eq i32 %lane, %win0

  %ob64  = shl i64 %slot64, 6 ; slot * 64
  %b2    = shl i32 %blk, 1
  %b2_64 = zext i32 %b2 to i64
  %o0_i  = add i64 %ob64, %b2_64
  br i1 %isw0, label %wr0, label %r1

wr0:
  %pv0 = getelementptr inbounds float, ptr addrspace(1) %out_val, i64 %o0_i
  %pk0 = getelementptr inbounds i32,   ptr addrspace(1) %out_idx, i64 %o0_i
  store float %v0, ptr addrspace(1) %pv0, align 4
  store i32   %k0, ptr addrspace(1) %pk0, align 4
  br label %r1

r1:
  ; Winner lane promotes its 2nd-best (v1, k1) into (v0, k0)
  %va1   = select i1 %isw0, float %v1, float %v0
  %ka1   = select i1 %isw0, i32 %k1, i32 %k0
  %mx1   = call float @w32_max(float %va1)
  %eq1   = fcmp oeq float %va1, %mx1
  %bal1  = call i32 @llvm.amdgcn.ballot.i32(i1 %eq1)
  %win1  = call i32 @llvm.cttz.i32(i32 %bal1, i1 true)
  %isw1  = icmp eq i32 %lane, %win1
  br i1 %isw1, label %wr1, label %exit

wr1:
  %o1_i = add i64 %o0_i, 1
  %pv1  = getelementptr inbounds float, ptr addrspace(1) %out_val, i64 %o1_i
  %pk1  = getelementptr inbounds i32,   ptr addrspace(1) %out_idx, i64 %o1_i
  store float %va1, ptr addrspace(1) %pv1, align 4
  store i32   %ka1, ptr addrspace(1) %pk1, align 4
  br label %exit

exit:
  ret void
}

define amdgpu_kernel void @df_topk_s2_w32(
    ptr addrspace(1) noalias readonly %in_val,    ; [n_prop, 64]
    ptr addrspace(1) noalias readonly %in_idx,    ; [n_prop, 64]
    ptr addrspace(1) noalias writeonly %top_val,  ; [n_prop, 16]
    ptr addrspace(1) noalias writeonly %top_idx) #1 {
entry:
  %lane   = call i32 @llvm.amdgcn.workitem.id.x() ; 0..31
  %slot   = call i32 @llvm.amdgcn.workgroup.id.x() ; 0..(n_prop - 1)
  %slot64 = zext i32 %slot to i64
  %in_b   = shl i64 %slot64, 6 ; slot * 64
  %out_b  = shl i64 %slot64, 4 ; slot * 16
  %l64    = zext i32 %lane to i64
  %i0     = add i64 %in_b, %l64
  %i1     = add i64 %i0, 32

  %pv0 = getelementptr inbounds float, ptr addrspace(1) %in_val, i64 %i0
  %pk0 = getelementptr inbounds i32,   ptr addrspace(1) %in_idx, i64 %i0
  %pv1 = getelementptr inbounds float, ptr addrspace(1) %in_val, i64 %i1
  %pk1 = getelementptr inbounds i32,   ptr addrspace(1) %in_idx, i64 %i1
  %a0  = load float, ptr addrspace(1) %pv0, align 4
  %id0 = load i32,   ptr addrspace(1) %pk0, align 4
  %a1  = load float, ptr addrspace(1) %pv1, align 4
  %id1 = load i32,   ptr addrspace(1) %pk1, align 4

  ; Keep larger in (v0, k0), smaller in (v1, k1)
  %sw   = fcmp ogt float %a1, %a0
  %v0_i = select i1 %sw, float %a1, float %a0
  %k0_i = select i1 %sw, i32 %id1, i32 %id0
  %v1_i = select i1 %sw, float %a0, float %a1
  %k1_i = select i1 %sw, i32 %id0, i32 %id1
  br label %kloop

kloop:
  %it  = phi i32   [ 0, %entry ],     [ %it_n, %knext ]
  %v0  = phi float [ %v0_i, %entry ], [ %v0_n, %knext ]
  %k0  = phi i32   [ %k0_i, %entry ], [ %k0_n, %knext ]
  %v1  = phi float [ %v1_i, %entry ], [ %v1_n, %knext ]
  %k1  = phi i32   [ %k1_i, %entry ], [ %k1_n, %knext ]
  %ck  = icmp ult i32 %it, 16
  br i1 %ck, label %kbody, label %exit

kbody:
  %mx   = call float @w32_max(float %v0)
  %eq   = fcmp oeq float %v0, %mx
  %bal  = call i32 @llvm.amdgcn.ballot.i32(i1 %eq)
  %win  = call i32 @llvm.cttz.i32(i32 %bal, i1 true)
  %isw  = icmp eq i32 %lane, %win
  br i1 %isw, label %wr, label %knext

wr:
  %it64 = zext i32 %it to i64
  %oi   = add i64 %out_b, %it64
  %ptv  = getelementptr inbounds float, ptr addrspace(1) %top_val, i64 %oi
  %ptk  = getelementptr inbounds i32,   ptr addrspace(1) %top_idx, i64 %oi
  store float %v0, ptr addrspace(1) %ptv, align 4
  store i32   %k0, ptr addrspace(1) %ptk, align 4
  br label %knext

knext:
  %v0_n = select i1 %isw, float %v1, float %v0
  %k0_n = select i1 %isw, i32 %k1, i32 %k0
  %v1_n = select i1 %isw, float 0xFFF0000000000000, float %v1
  %k1_n = select i1 %isw, i32 0, i32 %k1
  %it_n = add i32 %it, 1
  br label %kloop

exit:
  ret void
}

; ---------- 45. Stage 8D / Track A11a: 4-Wave Split-D Ping-Pong Distributed-Softmax FP16 WMMA FlashAttention-2 ----------
; Grid: (((B + 15) / 16) * 16) * 128, WG = 128 (4 Wave32s, each owns 64 cols of D=256 + 4 rows of softmax = 4x less softmax!)
@fa_s_lds = internal addrspace(3) global [2 x [4 x [16 x [16 x float]]]] undef, align 16
@fa_p_lds = internal addrspace(3) global [2 x [256 x half]] undef, align 16
@fa_a_lds = internal addrspace(3) global [2 x [16 x float]] undef, align 16
@fa_v_lds = internal addrspace(3) global [4 x [64 x [16 x half]]] undef, align 16

define internal fastcc float @w16_max(float %v) alwaysinline {
  %i1 = bitcast float %v to i32
  %s8 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i1, i32 8223) ; XOR 8
  %f8 = bitcast i32 %s8 to float
  %m8 = call float @llvm.maxnum.f32(float %v, float %f8)
  %i2 = bitcast float %m8 to i32
  %s4 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i2, i32 4127) ; XOR 4
  %f4 = bitcast i32 %s4 to float
  %m4 = call float @llvm.maxnum.f32(float %m8, float %f4)
  %i3 = bitcast float %m4 to i32
  %s2 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i3, i32 2079) ; XOR 2
  %f2 = bitcast i32 %s2 to float
  %m2 = call float @llvm.maxnum.f32(float %m4, float %f2)
  %i4 = bitcast float %m2 to i32
  %s1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i4, i32 1055) ; XOR 1
  %f1 = bitcast i32 %s1 to float
  %m1 = call float @llvm.maxnum.f32(float %m2, float %f1)
  ret float %m1
}

define internal fastcc float @w16_sum(float %v) alwaysinline {
  %i1 = bitcast float %v to i32
  %s8 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i1, i32 8223)
  %f8 = bitcast i32 %s8 to float
  %a8 = fadd float %v, %f8
  %i2 = bitcast float %a8 to i32
  %s4 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i2, i32 4127)
  %f4 = bitcast i32 %s4 to float
  %a4 = fadd float %a8, %f4
  %i3 = bitcast float %a4 to i32
  %s2 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i3, i32 2079)
  %f2 = bitcast i32 %s2 to float
  %a2 = fadd float %a4, %f2
  %i4 = bitcast float %a2 to i32
  %s1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i4, i32 1055)
  %f1 = bitcast i32 %s1 to float
  %a1 = fadd float %a2, %f1
  ret float %a1
}

define internal fastcc <16 x half> @fa_load_q16_scaled(ptr addrspace(1) %p) alwaysinline {
  %p1 = getelementptr inbounds float, ptr addrspace(1) %p, i64 4
  %p2 = getelementptr inbounds float, ptr addrspace(1) %p, i64 8
  %p3 = getelementptr inbounds float, ptr addrspace(1) %p, i64 12
  %v0 = load <4 x float>, ptr addrspace(1) %p,  align 16
  %v1 = load <4 x float>, ptr addrspace(1) %p1, align 16
  %v2 = load <4 x float>, ptr addrspace(1) %p2, align 16
  %v3 = load <4 x float>, ptr addrspace(1) %p3, align 16
  %s0 = fmul <4 x float> %v0, <float 0.0625, float 0.0625, float 0.0625, float 0.0625>
  %s1 = fmul <4 x float> %v1, <float 0.0625, float 0.0625, float 0.0625, float 0.0625>
  %s2 = fmul <4 x float> %v2, <float 0.0625, float 0.0625, float 0.0625, float 0.0625>
  %s3 = fmul <4 x float> %v3, <float 0.0625, float 0.0625, float 0.0625, float 0.0625>
  %h0 = fptrunc <4 x float> %s0 to <4 x half>
  %h1 = fptrunc <4 x float> %s1 to <4 x half>
  %h2 = fptrunc <4 x float> %s2 to <4 x half>
  %h3 = fptrunc <4 x float> %s3 to <4 x half>
  %h01 = shufflevector <4 x half> %h0, <4 x half> %h1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %h23 = shufflevector <4 x half> %h2, <4 x half> %h3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %h16 = shufflevector <8 x half> %h01, <8 x half> %h23, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  ret <16 x half> %h16
}

define internal fastcc <16 x half> @fa_load_k16(ptr addrspace(1) %p) alwaysinline {
  %p1 = getelementptr inbounds half, ptr addrspace(1) %p, i64 8
  %k0 = load <8 x half>, ptr addrspace(1) %p,  align 16
  %k1 = load <8 x half>, ptr addrspace(1) %p1, align 16
  %k16 = shufflevector <8 x half> %k0, <8 x half> %k1, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  ret <16 x half> %k16
}

define internal fastcc { float, float } @fa_softmax_row_dist(
    i32 %slot, float %m_old, float %l_old, i32 %k_pos, i32 %q_pos,
    i32 %row, i32 %l16) alwaysinline {
  %ps0 = getelementptr inbounds [2 x [4 x [16 x [16 x float]]]], ptr addrspace(3) @fa_s_lds, i32 0, i32 %slot, i32 0, i32 %row, i32 %l16
  %ps1 = getelementptr inbounds [2 x [4 x [16 x [16 x float]]]], ptr addrspace(3) @fa_s_lds, i32 0, i32 %slot, i32 1, i32 %row, i32 %l16
  %ps2 = getelementptr inbounds [2 x [4 x [16 x [16 x float]]]], ptr addrspace(3) @fa_s_lds, i32 0, i32 %slot, i32 2, i32 %row, i32 %l16
  %ps3 = getelementptr inbounds [2 x [4 x [16 x [16 x float]]]], ptr addrspace(3) @fa_s_lds, i32 0, i32 %slot, i32 3, i32 %row, i32 %l16
  %v0  = load float, ptr addrspace(3) %ps0, align 4
  %v1  = load float, ptr addrspace(3) %ps1, align 4
  %v2  = load float, ptr addrspace(3) %ps2, align 4
  %v3  = load float, ptr addrspace(3) %ps3, align 4
  %s01 = fadd float %v0, %v1
  %s23 = fadd float %v2, %v3
  %s_raw = fadd float %s01, %s23

  %valid = icmp ule i32 %k_pos, %q_pos
  %s     = select i1 %valid, float %s_raw, float -1.0e30
  %mb    = call fastcc float @w16_max(float %s)
  %mn    = call float @llvm.maxnum.f32(float %m_old, float %mb)
  %dm    = fsub float %m_old, %mn
  %alpha = call float @fast_exp(float %dm)
  %ds    = fsub float %s, %mn
  %p0    = call float @fast_exp(float %ds)
  %p     = select i1 %valid, float %p0, float 0.0
  %lb    = call fastcc float @w16_sum(float %p)
  %la    = fmul float %l_old, %alpha
  %ln    = fadd float %la, %lb
  %ph    = fptrunc float %p to half
  %r16   = shl i32 %row, 4
  %pi    = add i32 %r16, %l16
  %pp    = getelementptr inbounds [2 x [256 x half]], ptr addrspace(3) @fa_p_lds, i32 0, i32 %slot, i32 %pi
  store half %ph, ptr addrspace(3) %pp, align 2
  %is0   = icmp eq i32 %l16, 0
  br i1 %is0, label %st_a, label %ret_st
st_a:
  %pa    = getelementptr inbounds [2 x [16 x float]], ptr addrspace(3) @fa_a_lds, i32 0, i32 %slot, i32 %row
  store float %alpha, ptr addrspace(3) %pa, align 4
  br label %ret_st
ret_st:
  %rv0   = insertvalue { float, float } undef, float %mn, 0
  %rv1   = insertvalue { float, float } %rv0,  float %ln, 1
  ret { float, float } %rv1
}

define internal fastcc <8 x float> @fa_load_a8(i32 %slot, i32 %half) alwaysinline {
  %r1 = add i32 %half, 2
  %r2 = add i32 %half, 4
  %r3 = add i32 %half, 6
  %r4 = add i32 %half, 8
  %r5 = add i32 %half, 10
  %r6 = add i32 %half, 12
  %r7 = add i32 %half, 14
  %p0 = getelementptr inbounds [2 x [16 x float]], ptr addrspace(3) @fa_a_lds, i32 0, i32 %slot, i32 %half
  %p1 = getelementptr inbounds [2 x [16 x float]], ptr addrspace(3) @fa_a_lds, i32 0, i32 %slot, i32 %r1
  %p2 = getelementptr inbounds [2 x [16 x float]], ptr addrspace(3) @fa_a_lds, i32 0, i32 %slot, i32 %r2
  %p3 = getelementptr inbounds [2 x [16 x float]], ptr addrspace(3) @fa_a_lds, i32 0, i32 %slot, i32 %r3
  %p4 = getelementptr inbounds [2 x [16 x float]], ptr addrspace(3) @fa_a_lds, i32 0, i32 %slot, i32 %r4
  %p5 = getelementptr inbounds [2 x [16 x float]], ptr addrspace(3) @fa_a_lds, i32 0, i32 %slot, i32 %r5
  %p6 = getelementptr inbounds [2 x [16 x float]], ptr addrspace(3) @fa_a_lds, i32 0, i32 %slot, i32 %r6
  %p7 = getelementptr inbounds [2 x [16 x float]], ptr addrspace(3) @fa_a_lds, i32 0, i32 %slot, i32 %r7
  %a0 = load float, ptr addrspace(3) %p0, align 4
  %a1 = load float, ptr addrspace(3) %p1, align 4
  %a2 = load float, ptr addrspace(3) %p2, align 4
  %a3 = load float, ptr addrspace(3) %p3, align 4
  %a4 = load float, ptr addrspace(3) %p4, align 4
  %a5 = load float, ptr addrspace(3) %p5, align 4
  %a6 = load float, ptr addrspace(3) %p6, align 4
  %a7 = load float, ptr addrspace(3) %p7, align 4
  %v0 = insertelement <8 x float> undef, float %a0, i32 0
  %v1 = insertelement <8 x float> %v0,   float %a1, i32 1
  %v2 = insertelement <8 x float> %v1,   float %a2, i32 2
  %v3 = insertelement <8 x float> %v2,   float %a3, i32 3
  %v4 = insertelement <8 x float> %v3,   float %a4, i32 4
  %v5 = insertelement <8 x float> %v4,   float %a5, i32 5
  %v6 = insertelement <8 x float> %v5,   float %a6, i32 6
  %v7 = insertelement <8 x float> %v6,   float %a7, i32 7
  ret <8 x float> %v7
}

define internal fastcc void @fa_store_v16_t(
    ptr addrspace(3) %p0, <16 x half> %v16, i1 %is_odd) alwaysinline {
  %iv = bitcast <16 x half> %v16 to <8 x i32>
  %w0 = extractelement <8 x i32> %iv, i32 0
  %p0_p = call i32 @llvm.amdgcn.ds.swizzle(i32 %w0, i32 1055)
  %l0a = and i32 %w0, 65535
  %l0b = shl i32 %p0_p, 16
  %lo0 = or i32 %l0a, %l0b
  %h0a = lshr i32 %p0_p, 16
  %h0b = and i32 %w0, -65536
  %hi0 = or i32 %h0a, %h0b
  %pk0 = select i1 %is_odd, i32 %hi0, i32 %lo0
  store i32 %pk0, ptr addrspace(3) %p0, align 4

  %w1 = extractelement <8 x i32> %iv, i32 1
  %p1_p = call i32 @llvm.amdgcn.ds.swizzle(i32 %w1, i32 1055)
  %l1a = and i32 %w1, 65535
  %l1b = shl i32 %p1_p, 16
  %lo1 = or i32 %l1a, %l1b
  %h1a = lshr i32 %p1_p, 16
  %h1b = and i32 %w1, -65536
  %hi1 = or i32 %h1a, %h1b
  %pk1 = select i1 %is_odd, i32 %hi1, i32 %lo1
  %q1  = getelementptr inbounds half, ptr addrspace(3) %p0, i32 32
  store i32 %pk1, ptr addrspace(3) %q1, align 4

  %w2 = extractelement <8 x i32> %iv, i32 2
  %p2_p = call i32 @llvm.amdgcn.ds.swizzle(i32 %w2, i32 1055)
  %l2a = and i32 %w2, 65535
  %l2b = shl i32 %p2_p, 16
  %lo2 = or i32 %l2a, %l2b
  %h2a = lshr i32 %p2_p, 16
  %h2b = and i32 %w2, -65536
  %hi2 = or i32 %h2a, %h2b
  %pk2 = select i1 %is_odd, i32 %hi2, i32 %lo2
  %q2  = getelementptr inbounds half, ptr addrspace(3) %p0, i32 64
  store i32 %pk2, ptr addrspace(3) %q2, align 4

  %w3 = extractelement <8 x i32> %iv, i32 3
  %p3_p = call i32 @llvm.amdgcn.ds.swizzle(i32 %w3, i32 1055)
  %l3a = and i32 %w3, 65535
  %l3b = shl i32 %p3_p, 16
  %lo3 = or i32 %l3a, %l3b
  %h3a = lshr i32 %p3_p, 16
  %h3b = and i32 %w3, -65536
  %hi3 = or i32 %h3a, %h3b
  %pk3 = select i1 %is_odd, i32 %hi3, i32 %lo3
  %q3  = getelementptr inbounds half, ptr addrspace(3) %p0, i32 96
  store i32 %pk3, ptr addrspace(3) %q3, align 4

  %w4 = extractelement <8 x i32> %iv, i32 4
  %p4_p = call i32 @llvm.amdgcn.ds.swizzle(i32 %w4, i32 1055)
  %l4a = and i32 %w4, 65535
  %l4b = shl i32 %p4_p, 16
  %lo4 = or i32 %l4a, %l4b
  %h4a = lshr i32 %p4_p, 16
  %h4b = and i32 %w4, -65536
  %hi4 = or i32 %h4a, %h4b
  %pk4 = select i1 %is_odd, i32 %hi4, i32 %lo4
  %q4  = getelementptr inbounds half, ptr addrspace(3) %p0, i32 128
  store i32 %pk4, ptr addrspace(3) %q4, align 4

  %w5 = extractelement <8 x i32> %iv, i32 5
  %p5_p = call i32 @llvm.amdgcn.ds.swizzle(i32 %w5, i32 1055)
  %l5a = and i32 %w5, 65535
  %l5b = shl i32 %p5_p, 16
  %lo5 = or i32 %l5a, %l5b
  %h5a = lshr i32 %p5_p, 16
  %h5b = and i32 %w5, -65536
  %hi5 = or i32 %h5a, %h5b
  %pk5 = select i1 %is_odd, i32 %hi5, i32 %lo5
  %q5  = getelementptr inbounds half, ptr addrspace(3) %p0, i32 160
  store i32 %pk5, ptr addrspace(3) %q5, align 4

  %w6 = extractelement <8 x i32> %iv, i32 6
  %p6_p = call i32 @llvm.amdgcn.ds.swizzle(i32 %w6, i32 1055)
  %l6a = and i32 %w6, 65535
  %l6b = shl i32 %p6_p, 16
  %lo6 = or i32 %l6a, %l6b
  %h6a = lshr i32 %p6_p, 16
  %h6b = and i32 %w6, -65536
  %hi6 = or i32 %h6a, %h6b
  %pk6 = select i1 %is_odd, i32 %hi6, i32 %lo6
  %q6  = getelementptr inbounds half, ptr addrspace(3) %p0, i32 192
  store i32 %pk6, ptr addrspace(3) %q6, align 4

  %w7 = extractelement <8 x i32> %iv, i32 7
  %p7_p = call i32 @llvm.amdgcn.ds.swizzle(i32 %w7, i32 1055)
  %l7a = and i32 %w7, 65535
  %l7b = shl i32 %p7_p, 16
  %lo7 = or i32 %l7a, %l7b
  %h7a = lshr i32 %p7_p, 16
  %h7b = and i32 %w7, -65536
  %hi7 = or i32 %h7a, %h7b
  %pk7 = select i1 %is_odd, i32 %hi7, i32 %lo7
  %q7  = getelementptr inbounds half, ptr addrspace(3) %p0, i32 224
  store i32 %pk7, ptr addrspace(3) %q7, align 4
  ret void
}

define internal fastcc <16 x half> @fa_load_vcol16(i32 %wave, i32 %col_in_64) alwaysinline {
  %vp0 = getelementptr inbounds [4 x [64 x [16 x half]]], ptr addrspace(3) @fa_v_lds, i32 0, i32 %wave, i32 %col_in_64, i32 0
  %vp1 = getelementptr inbounds half, ptr addrspace(3) %vp0, i32 8
  %v0  = load <8 x half>, ptr addrspace(3) %vp0, align 16
  %v1  = load <8 x half>, ptr addrspace(3) %vp1, align 16
  %v16 = shufflevector <8 x half> %v0, <8 x half> %v1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %v16
}

; (fa_store_o16_gated inlined as LDS-backed loop in qsa_flash_wmma_f16_w32)

@fa_ml_lds = internal addrspace(3) global [2 x [16 x [2 x float]]] undef, align 16

; 2-Head-Shared kvh-OUTER 4-Wave Split-D FP16 WMMA Paged FlashAttention-2 Prefill (MALL-resident 22MB/kvh, 0 spills!)
; Grid = (n_qt * 8) * 128, WG = 128 (4 waves, 64D/wave; first n_qt*4 WGs = kvh 0, next n_qt*4 WGs = kvh 1!)
; (qsa_flash_wmma_f16_w32 superseded by qsa_flash_wmma_8w_w32 + unified qsa_gqa_attn_w32)

; Split-K Flash-Decoding WMMA helper: handles 1 row of B<=8 with DDTree branch_split & fast all_ok path!
define internal fastcc { float, float } @fa_softmax_row_splitk(
    i32 %slot, float %m_old, float %l_old, i32 %k_pos, i32 %row, i32 %base_seq_len, i32 %branch_split, i1 %all_ok, i32 %l16) alwaysinline {
  %ps0 = getelementptr inbounds [2 x [4 x [16 x [16 x float]]]], ptr addrspace(3) @fa_s_lds, i32 0, i32 %slot, i32 0, i32 %row, i32 %l16
  %ps1 = getelementptr inbounds [2 x [4 x [16 x [16 x float]]]], ptr addrspace(3) @fa_s_lds, i32 0, i32 %slot, i32 1, i32 %row, i32 %l16
  %ps2 = getelementptr inbounds [2 x [4 x [16 x [16 x float]]]], ptr addrspace(3) @fa_s_lds, i32 0, i32 %slot, i32 2, i32 %row, i32 %l16
  %ps3 = getelementptr inbounds [2 x [4 x [16 x [16 x float]]]], ptr addrspace(3) @fa_s_lds, i32 0, i32 %slot, i32 3, i32 %row, i32 %l16
  %v0  = load float, ptr addrspace(3) %ps0, align 4
  %v1  = load float, ptr addrspace(3) %ps1, align 4
  %v2  = load float, ptr addrspace(3) %ps2, align 4
  %v3  = load float, ptr addrspace(3) %ps3, align 4
  %s01 = fadd float %v0, %v1
  %s23 = fadd float %v2, %v3
  %s_raw = fadd float %s01, %s23

  %tok_row = and i32 %row, 7
  %tv    = call i1 @gqa8_tok_valid(i32 %k_pos, i32 %tok_row, i32 %base_seq_len, i32 %branch_split)
  %valid = or i1 %all_ok, %tv
  %s     = select i1 %valid, float %s_raw, float -1.0e30
  %mb    = call fastcc float @w16_max(float %s)
  %mn    = call float @llvm.maxnum.f32(float %m_old, float %mb)
  %dm    = fsub float %m_old, %mn
  %alpha = call float @fast_exp(float %dm)
  %ds    = fsub float %s, %mn
  %p0    = call float @fast_exp(float %ds)
  %p     = select i1 %valid, float %p0, float 0.0
  %lb    = call fastcc float @w16_sum(float %p)
  %la    = fmul float %l_old, %alpha
  %ln    = fadd float %la, %lb
  %ph    = fptrunc float %p to half
  %r16   = shl i32 %row, 4
  %pi    = add i32 %r16, %l16
  %pp    = getelementptr inbounds [2 x [256 x half]], ptr addrspace(3) @fa_p_lds, i32 0, i32 %slot, i32 %pi
  store half %ph, ptr addrspace(3) %pp, align 2
  %is0   = icmp eq i32 %l16, 0
  br i1 %is0, label %st_a, label %ret_st
st_a:
  %pa    = getelementptr inbounds [2 x [16 x float]], ptr addrspace(3) @fa_a_lds, i32 0, i32 %slot, i32 %row
  store float %alpha, ptr addrspace(3) %pa, align 4
  br label %ret_st
ret_st:
  %rv0   = insertvalue { float, float } undef, float %mn, 0
  %rv1   = insertvalue { float, float } %rv0,  float %ln, 1
  ret { float, float } %rv1
}

; (fa_store_part_o8 inlined as LDS-backed loop in qsa_flash_splitk_wmma_w32)

; 2-Head-Packed Split-K Flash-Decoding FP16 WMMA for B=2..8 (2x less KV bandwidth, 0 extra WMMAs/VGPRs/LDS!)
; Grid = (n_splits * 8) * 128, WG = 128 (4 waves, 64D/wave; rows 0..7 = h0, rows 8..15 = h0+1)
define amdgpu_kernel void @qsa_flash_splitk_wmma_w32(
    ptr addrspace(1) noalias readonly %q_in_all,   ; [B, 16, 256] F32
    ptr addrspace(1) noalias readonly %k_cache,    ; [num_pages*16, 2, 256] FP16/Q8/Q4 Paged KV
    ptr addrspace(1) noalias readonly %v_cache,
    ptr addrspace(1) noalias readonly %k_sc,
    ptr addrspace(1) noalias readonly %v_sc,
    ptr addrspace(1) noalias readonly %page_table, ; [max_pages] i32
    ptr addrspace(1) noalias writeonly %part_m,    ; [B, 16, n_splits]
    ptr addrspace(1) noalias writeonly %part_l,    ; [B, 16, n_splits]
    ptr addrspace(1) noalias writeonly %part_o,    ; [B, 16, n_splits, 256]
    i32 %base_seq_len,
    i32 %n_splits,
    i32 %branch_split,
    i32 %B) #0 {
entry:
  %tid    = call i32 @llvm.amdgcn.workitem.id.x() ; 0..127
  %gid    = call i32 @llvm.amdgcn.workgroup.id.x(); 0..(n_splits*8 - 1)
  %wave   = lshr i32 %tid, 5                      ; 0..3 -> d_wave = wave*64
  %lane   = and i32 %tid, 31
  %l16    = and i32 %lane, 15
  %half   = lshr i32 %lane, 4
  %sp     = lshr i32 %gid, 3                      ; 0..n_splits-1 (adjacent 4 WGs share 1 KV head in MALL!)
  %hg     = and i32 %gid, 7                       ; 0..7 -> 2 Q-heads (h0=2*hg, h1=2*hg+1)
  %kvh    = lshr i32 %hg, 2                       ; 0 or 1
  %h0     = shl i32 %hg, 1                        ; 0,2,4,...,14
  %Bm1    = sub i32 %B, 1
  %d_wave = shl i32 %wave, 6
  %dw64   = zext i32 %d_wave to i64
  %kvh64  = zext i32 %kvh to i64
  %kvh256 = shl i64 %kvh64, 8

  ; Pack 2 Q-heads into ONE 16x16 WMMA: lanes 0..7 load h0[0..B-1], lanes 8..15 load h1[0..B-1]!
  %is_h1  = lshr i32 %l16, 3
  %b_row  = and i32 %l16, 7
  %q_ok0  = icmp ult i32 %b_row, %B
  %q_cl0  = select i1 %q_ok0, i32 %b_row, i32 %Bm1
  %h_lane = add i32 %h0, %is_h1
  %h_l64  = zext i32 %h_lane to i64
  %h256   = shl i64 %h_l64, 8
  %q_cl64 = zext i32 %q_cl0 to i64
  %q_off0 = shl i64 %q_cl64, 12
  %q_off1 = add i64 %q_off0, %h256
  %q_off  = add i64 %q_off1, %dw64
  %pq0    = getelementptr inbounds float, ptr addrspace(1) %q_in_all, i64 %q_off
  %pq1    = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 16
  %pq2    = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 32
  %pq3    = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 48
  %q0     = call fastcc <16 x half> @fa_load_q16_scaled(ptr addrspace(1) %pq0)
  %q1     = call fastcc <16 x half> @fa_load_q16_scaled(ptr addrspace(1) %pq1)
  %q2     = call fastcc <16 x half> @fa_load_q16_scaled(ptr addrspace(1) %pq2)
  %q3     = call fastcc <16 x half> @fa_load_q16_scaled(ptr addrspace(1) %pq3)

  ; Page-aligned Split-K range (every iteration is 1 exact 16-token KV page!)
  %max_seq = add i32 %base_seq_len, %Bm1
  %max_m1  = sub i32 %max_seq, 1
  %ms_p15  = add i32 %max_seq, 15
  %n_pages = lshr i32 %ms_p15, 4
  %ns_m1   = sub i32 %n_splits, 1
  %np_add  = add i32 %n_pages, %ns_m1
  %pg_chk  = udiv i32 %np_add, %n_splits
  %pg_s    = mul i32 %sp, %pg_chk
  %pg_e0   = add i32 %pg_s, %pg_chk
  %lt_e    = icmp ult i32 %pg_e0, %n_pages
  %pg_e    = select i1 %lt_e, i32 %pg_e0, i32 %n_pages

  ; All 16 rows active: rows 0..7 = head h0, rows 8..15 = head h1!
  %r0  = add i32 %half, 0
  %r1  = add i32 %half, 2
  %r2  = add i32 %half, 4
  %r3  = add i32 %half, 6
  %r4  = add i32 %half, 8
  %r5  = add i32 %half, 10
  %r6  = add i32 %half, 12
  %r7  = add i32 %half, 14
  %w2  = shl i32 %wave, 1
  %ra  = add i32 %w2, %half
  %rb  = add i32 %ra, 8

  %pl_o  = shl i32 %l16, 4
  %h_v32 = shl i32 %half, 5
  %h_v32_64 = zext i32 %h_v32 to i64
  %v_odd = and i32 %l16, 1
  %v_iso = icmp ne i32 %v_odd, 0
  %v_pr  = and i32 %l16, 14
  %v_cb  = or i32 %h_v32, %v_odd
  %pvl_b = getelementptr inbounds [4 x [64 x [16 x half]]], ptr addrspace(3) @fa_v_lds, i32 0, i32 %wave, i32 %v_cb, i32 %v_pr
  %vc0 = add i32 %l16, 0
  %vc1 = add i32 %l16, 16
  %vc2 = add i32 %l16, 32
  %vc3 = add i32 %l16, 48
  br label %pg_loop

pg_loop:
  %pg  = phi i32 [ %pg_s, %entry ], [ %pg_n, %pg_body ]
  %o0  = phi <8 x float> [ zeroinitializer, %entry ], [ %o0_n, %pg_body ]
  %o1  = phi <8 x float> [ zeroinitializer, %entry ], [ %o1_n, %pg_body ]
  %o2  = phi <8 x float> [ zeroinitializer, %entry ], [ %o2_n, %pg_body ]
  %o3  = phi <8 x float> [ zeroinitializer, %entry ], [ %o3_n, %pg_body ]
  %ma  = phi float [ -1.0e30, %entry ], [ %ma_n, %pg_body ]
  %la  = phi float [ 0.0, %entry ], [ %la_n, %pg_body ]
  %mb  = phi float [ -1.0e30, %entry ], [ %mb_n, %pg_body ]
  %lb  = phi float [ 0.0, %entry ], [ %lb_n, %pg_body ]
  %cp  = icmp ult i32 %pg, %pg_e
  br i1 %cp, label %pg_body, label %epilogue

pg_body:
  %slot   = and i32 %pg, 1
  %tb     = shl i32 %pg, 4
  %k_pos  = add i32 %tb, %l16
  %k_ok   = icmp ult i32 %k_pos, %max_seq
  %k_cl   = select i1 %k_ok, i32 %k_pos, i32 %max_m1
  %pg64   = zext i32 %pg to i64
  %ppg    = getelementptr inbounds i32, ptr addrspace(1) %page_table, i64 %pg64
  %phys   = load i32, ptr addrspace(1) %ppg, align 4
  %ph16   = shl i32 %phys, 4
  %kinp   = and i32 %k_cl, 15
  %k_phys = or i32 %ph16, %kinp
  %k_cl64 = zext i32 %k_phys to i64
  %k_off0 = shl i64 %k_cl64, 9
  %k_off1 = add i64 %k_off0, %kvh256
  %k_off  = add i64 %k_off1, %dw64
  %k_sci0 = shl i64 %k_cl64, 1
  %k_scid = or i64 %k_sci0, %kvh64
  %k_o2   = add i64 %k_off, 32
  %kp0 = call { <16 x half>, <16 x half> } @kv_load32_f16(ptr addrspace(1) %k_cache, ptr addrspace(1) %k_sc, i64 %k_off, i64 %k_scid)
  %kb0 = extractvalue { <16 x half>, <16 x half> } %kp0, 0
  %kb1 = extractvalue { <16 x half>, <16 x half> } %kp0, 1
  %sc0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q0, <16 x half> %kb0, <8 x float> zeroinitializer)
  %sc1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q1, <16 x half> %kb1, <8 x float> %sc0)
  %kp1 = call { <16 x half>, <16 x half> } @kv_load32_f16(ptr addrspace(1) %k_cache, ptr addrspace(1) %k_sc, i64 %k_o2,  i64 %k_scid)
  %kb2 = extractvalue { <16 x half>, <16 x half> } %kp1, 0
  %kb3 = extractvalue { <16 x half>, <16 x half> } %kp1, 1
  %sc2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q2, <16 x half> %kb2, <8 x float> %sc1)
  %sc3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %q3, <16 x half> %kb3, <8 x float> %sc2)

  ; Store all 16 rows (rows 0..7 = h0, rows 8..15 = h1)
  %ps_w0 = getelementptr inbounds [2 x [4 x [16 x [16 x float]]]], ptr addrspace(3) @fa_s_lds, i32 0, i32 %slot, i32 %wave, i32 %r0, i32 %l16
  %ps_w1 = getelementptr inbounds [2 x [4 x [16 x [16 x float]]]], ptr addrspace(3) @fa_s_lds, i32 0, i32 %slot, i32 %wave, i32 %r1, i32 %l16
  %ps_w2 = getelementptr inbounds [2 x [4 x [16 x [16 x float]]]], ptr addrspace(3) @fa_s_lds, i32 0, i32 %slot, i32 %wave, i32 %r2, i32 %l16
  %ps_w3 = getelementptr inbounds [2 x [4 x [16 x [16 x float]]]], ptr addrspace(3) @fa_s_lds, i32 0, i32 %slot, i32 %wave, i32 %r3, i32 %l16
  %ps_w4 = getelementptr inbounds [2 x [4 x [16 x [16 x float]]]], ptr addrspace(3) @fa_s_lds, i32 0, i32 %slot, i32 %wave, i32 %r4, i32 %l16
  %ps_w5 = getelementptr inbounds [2 x [4 x [16 x [16 x float]]]], ptr addrspace(3) @fa_s_lds, i32 0, i32 %slot, i32 %wave, i32 %r5, i32 %l16
  %ps_w6 = getelementptr inbounds [2 x [4 x [16 x [16 x float]]]], ptr addrspace(3) @fa_s_lds, i32 0, i32 %slot, i32 %wave, i32 %r6, i32 %l16
  %ps_w7 = getelementptr inbounds [2 x [4 x [16 x [16 x float]]]], ptr addrspace(3) @fa_s_lds, i32 0, i32 %slot, i32 %wave, i32 %r7, i32 %l16
  %e_s0 = extractelement <8 x float> %sc3, i32 0
  %e_s1 = extractelement <8 x float> %sc3, i32 1
  %e_s2 = extractelement <8 x float> %sc3, i32 2
  %e_s3 = extractelement <8 x float> %sc3, i32 3
  %e_s4 = extractelement <8 x float> %sc3, i32 4
  %e_s5 = extractelement <8 x float> %sc3, i32 5
  %e_s6 = extractelement <8 x float> %sc3, i32 6
  %e_s7 = extractelement <8 x float> %sc3, i32 7
  store float %e_s0, ptr addrspace(3) %ps_w0, align 4
  store float %e_s1, ptr addrspace(3) %ps_w1, align 4
  store float %e_s2, ptr addrspace(3) %ps_w2, align 4
  store float %e_s3, ptr addrspace(3) %ps_w3, align 4
  store float %e_s4, ptr addrspace(3) %ps_w4, align 4
  store float %e_s5, ptr addrspace(3) %ps_w5, align 4
  store float %e_s6, ptr addrspace(3) %ps_w6, align 4
  store float %e_s7, ptr addrspace(3) %ps_w7, align 4

  ; Overlap V[16, 64] load into LDS (shared by BOTH h0 and h1!)
  %v_off = add i64 %k_off, %h_v32_64
  %vp0   = call { <16 x half>, <16 x half> } @kv_load32_f16(ptr addrspace(1) %v_cache, ptr addrspace(1) %v_sc, i64 %v_off, i64 %k_scid)
  %va16  = extractvalue { <16 x half>, <16 x half> } %vp0, 0
  %vb16  = extractvalue { <16 x half>, <16 x half> } %vp0, 1
  %pvl2  = getelementptr inbounds half, ptr addrspace(3) %pvl_b, i32 256
  call fastcc void @fa_store_v16_t(ptr addrspace(3) %pvl_b, <16 x half> %va16, i1 %v_iso)
  call fastcc void @fa_store_v16_t(ptr addrspace(3) %pvl2,  <16 x half> %vb16, i1 %v_iso)

  call void @wg_barrier()

  ; Softmax for head h0 (row ra in 0..7) and head h1 (row rb in 8..15)
  %tb_p16 = add i32 %tb, 16
  %all_ok = icmp ule i32 %tb_p16, %base_seq_len
  %rva    = call fastcc { float, float } @fa_softmax_row_splitk(i32 %slot, float %ma, float %la, i32 %k_pos, i32 %ra, i32 %base_seq_len, i32 %branch_split, i1 %all_ok, i32 %l16)
  %ma_n   = extractvalue { float, float } %rva, 0
  %la_n   = extractvalue { float, float } %rva, 1
  %rvb    = call fastcc { float, float } @fa_softmax_row_splitk(i32 %slot, float %mb, float %lb, i32 %k_pos, i32 %rb, i32 %base_seq_len, i32 %branch_split, i1 %all_ok, i32 %l16)
  %mb_n   = extractvalue { float, float } %rvb, 0
  %lb_n   = extractvalue { float, float } %rvb, 1

  call void @wg_barrier()

  %ppl0 = getelementptr inbounds [2 x [256 x half]], ptr addrspace(3) @fa_p_lds, i32 0, i32 %slot, i32 %pl_o
  %ppl1 = getelementptr inbounds half, ptr addrspace(3) %ppl0, i32 8
  %pr0  = load <8 x half>, ptr addrspace(3) %ppl0, align 16
  %pr1  = load <8 x half>, ptr addrspace(3) %ppl1, align 16
  %p16  = shufflevector <8 x half> %pr0, <8 x half> %pr1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %av7  = call fastcc <8 x float> @fa_load_a8(i32 %slot, i32 %half)

  %vb0  = call fastcc <16 x half> @fa_load_vcol16(i32 %wave, i32 %vc0)
  %o0_s = fmul <8 x float> %o0, %av7
  %o0_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %p16, <16 x half> %vb0, <8 x float> %o0_s)
  %vb1  = call fastcc <16 x half> @fa_load_vcol16(i32 %wave, i32 %vc1)
  %o1_s = fmul <8 x float> %o1, %av7
  %o1_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %p16, <16 x half> %vb1, <8 x float> %o1_s)
  %vb2  = call fastcc <16 x half> @fa_load_vcol16(i32 %wave, i32 %vc2)
  %o2_s = fmul <8 x float> %o2, %av7
  %o2_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %p16, <16 x half> %vb2, <8 x float> %o2_s)
  %vb3  = call fastcc <16 x half> @fa_load_vcol16(i32 %wave, i32 %vc3)
  %o3_s = fmul <8 x float> %o3, %av7
  %o3_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %p16, <16 x half> %vb3, <8 x float> %o3_s)

  %pg_n = add i32 %pg, 1
  br label %pg_loop

epilogue:
  %is0_e = icmp eq i32 %l16, 0
  %ra_ok = icmp ult i32 %ra, %B
  %w_ml  = and i1 %is0_e, %ra_ok
  br i1 %w_ml, label %st_ml, label %st_o
st_ml:
  %ra16   = shl i32 %ra, 4
  %rah    = add i32 %ra16, %h0
  %ml_s32 = mul i32 %rah, %n_splits
  %ml_i32 = add i32 %ml_s32, %sp
  %ml_i64 = zext i32 %ml_i32 to i64
  %pm0    = getelementptr inbounds float, ptr addrspace(1) %part_m, i64 %ml_i64
  %pl0    = getelementptr inbounds float, ptr addrspace(1) %part_l, i64 %ml_i64
  store float %ma, ptr addrspace(1) %pm0, align 4
  store float %la, ptr addrspace(1) %pl0, align 4
  %ml1_32 = add i32 %ml_i32, %n_splits
  %ml1_64 = zext i32 %ml1_32 to i64
  %pm1    = getelementptr inbounds float, ptr addrspace(1) %part_m, i64 %ml1_64
  %pl1    = getelementptr inbounds float, ptr addrspace(1) %part_l, i64 %ml1_64
  store float %mb, ptr addrspace(1) %pm1, align 4
  store float %lb, ptr addrspace(1) %pl1, align 4
  br label %st_o
st_o:
  call void @wg_barrier()
  %l16_64 = zext i32 %l16 to i64
  %dc0    = add nuw i64 %dw64, %l16_64
  %elds   = getelementptr inbounds [128 x <8 x float>], ptr addrspace(3) @fa_s_lds, i32 0, i32 %tid
  %t8     = shl nuw i32 %tid, 3
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br label %ep_k
ep_k:
  %ek  = phi i32 [ 0, %st_o ], [ %ek_n, %ep_kn ]
  %c1  = icmp eq i32 %ek, 1
  %v1  = select i1 %c1, <8 x float> %o1, <8 x float> %o0
  %c2  = icmp eq i32 %ek, 2
  %v2  = select i1 %c2, <8 x float> %o2, <8 x float> %v1
  %c3  = icmp eq i32 %ek, 3
  %ov8 = select i1 %c3, <8 x float> %o3, <8 x float> %v2
  store <8 x float> %ov8, ptr addrspace(3) %elds, align 16
  %k16 = shl nuw i32 %ek, 4
  %k64 = zext i32 %k16 to i64
  %dcl = add nuw i64 %dc0, %k64
  br label %ep_i
ep_i:
  %ei  = phi i32 [ 0, %ep_k ], [ %ei_n, %ep_in ]
  %i2  = shl nuw i32 %ei, 1
  %bi  = add nuw i32 %i2, %half
  %oki = icmp ult i32 %bi, %B
  br i1 %oki, label %ep_st, label %ep_in
ep_st:
  %li0 = add nuw i32 %t8, %ei
  %li1 = add nuw i32 %li0, 4
  %pe0 = getelementptr inbounds [1024 x float], ptr addrspace(3) @fa_s_lds, i32 0, i32 %li0
  %pe1 = getelementptr inbounds [1024 x float], ptr addrspace(3) @fa_s_lds, i32 0, i32 %li1
  %vl0 = load float, ptr addrspace(3) %pe0, align 4
  %vl1 = load float, ptr addrspace(3) %pe1, align 4
  %b16 = shl nuw i32 %bi, 4
  %bh0 = add nuw i32 %b16, %h0
  %sl3 = mul nuw i32 %bh0, %n_splits
  %ix0 = add nuw i32 %sl3, %sp
  %ix06 = zext i32 %ix0 to i64
  %o256 = shl nuw i64 %ix06, 8
  %of0 = add nuw i64 %o256, %dcl
  %po0 = getelementptr inbounds float, ptr addrspace(1) %part_o, i64 %of0
  store float %vl0, ptr addrspace(1) %po0, align 4
  %ix1 = add nuw i32 %ix0, %n_splits
  %ix16 = zext i32 %ix1 to i64
  %o125 = shl nuw i64 %ix16, 8
  %of1 = add nuw i64 %o125, %dcl
  %po1 = getelementptr inbounds float, ptr addrspace(1) %part_o, i64 %of1
  store float %vl1, ptr addrspace(1) %po1, align 4
  br label %ep_in
ep_in:
  %ei_n = add nuw i32 %ei, 1
  %cei  = icmp ult i32 %ei_n, 4
  br i1 %cei, label %ep_i, label %ep_kn, !llvm.loop !0
ep_kn:
  %ek_n = add nuw i32 %ek, 1
  %cek  = icmp ult i32 %ek_n, 4
  br i1 %cek, label %ep_k, label %ep_done, !llvm.loop !0
ep_done:
  ret void
}

; ---------- 46. Fused HC RMSNorm + Per-32 Q8 Quantize (LDS-Staged Single-Read: eliminates 2.56 GB + 80 launches/chunk!) ----------
; Grid: (B * 4) * 128, WG = 128 (4 waves; caches 2048 floats = 8 KiB in LDS during sum_loop so qloop reads LDS!)
@lds_hc_x = internal addrspace(3) global [2048 x float] undef, align 16

define amdgpu_kernel void @hc_rmsnorm_q8_w32(
    ptr addrspace(1) noalias readonly %x_hc_all,
    ptr addrspace(1) noalias readonly %w_norm,
    ptr addrspace(1) noalias writeonly %out_xn_all,
    ptr addrspace(1) noalias writeonly %out_i8_all,
    ptr addrspace(1) noalias writeonly %out_sc_all,
    float %eps) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x() ; 0..127
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x() ; 0..(B*4-1)
  %b    = lshr i32 %gid, 2
  %s    = and i32 %gid, 3
  %b64  = zext i32 %b to i64
  %b8k  = shl i64 %b64, 13 ; b * 8192
  %b256 = shl i64 %b64, 8  ; b * 256 blocks
  %x_hc   = getelementptr inbounds float, ptr addrspace(1) %x_hc_all, i64 %b8k
  %out_xn = getelementptr inbounds half,  ptr addrspace(1) %out_xn_all, i64 %b8k
  %out_i8 = getelementptr inbounds i8,    ptr addrspace(1) %out_i8_all, i64 %b8k
  %out_sc = getelementptr inbounds float, ptr addrspace(1) %out_sc_all, i64 %b256
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %base = shl i32 %s, 11 ; s * 2048
  %t4   = shl i32 %tid, 2
  br label %sum_loop

sum_loop:
  %i  = phi i32 [ %t4, %entry ], [ %i_next, %sum_body ]
  %ss = phi float [ 0.0, %entry ], [ %ss_next, %sum_body ]
  %c  = icmp ult i32 %i, 2048
  br i1 %c, label %sum_body, label %reduce

sum_body:
  %idx = add i32 %base, %i
  %i64 = zext i32 %idx to i64
  %px  = getelementptr inbounds float, ptr addrspace(1) %x_hc, i64 %i64
  %v4  = load <4 x float>, ptr addrspace(1) %px, align 16
  %plx = getelementptr inbounds [2048 x float], ptr addrspace(3) @lds_hc_x, i32 0, i32 %i
  store <4 x float> %v4, ptr addrspace(3) %plx, align 16
  %v2  = fmul <4 x float> %v4, %v4
  %e0  = extractelement <4 x float> %v2, i32 0
  %e1  = extractelement <4 x float> %v2, i32 1
  %e2  = extractelement <4 x float> %v2, i32 2
  %e3  = extractelement <4 x float> %v2, i32 3
  %s01 = fadd float %e0, %e1
  %s23 = fadd float %e2, %e3
  %sl  = fadd float %s01, %s23
  %ss_next = fadd float %ss, %sl
  %i_next  = add i32 %i, 512
  br label %sum_loop

reduce:
  %wsum  = call float @w32_sum(float %ss)
  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %wr_lds, label %sync_lds

wr_lds:
  %pl = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 %wave
  store float %wsum, ptr addrspace(3) %pl, align 4
  br label %sync_lds

sync_lds:
  call void @wg_barrier()
  %p0l = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 0
  %p1l = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 1
  %p2l = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 2
  %p3l = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 3
  %v0l = load float, ptr addrspace(3) %p0l, align 4
  %v1l = load float, ptr addrspace(3) %p1l, align 4
  %v2l = load float, ptr addrspace(3) %p2l, align 4
  %v3l = load float, ptr addrspace(3) %p3l, align 4
  %sa  = fadd float %v0l, %v1l
  %sb  = fadd float %v2l, %v3l
  %tot = fadd float %sa, %sb
  %mn  = fmul float %tot, 0x3F40000000000000 ; 1/2048
  %me  = fadd float %mn, %eps
  %sq  = call float @llvm.sqrt.f32(float %me)
  %inv = call float @llvm.amdgcn.rcp.f32(float %sq)

  %s64_blk = shl i32 %s, 6    ; s * 64 blocks
  %w16_blk = shl i32 %wave, 4 ; wave * 16 blocks
  %blk0    = add i32 %s64_blk, %w16_blk
  br label %qloop

qloop:
  %j  = phi i32 [ 0, %sync_lds ], [ %j_n, %qnext ]
  %cq = icmp ult i32 %j, 16
  br i1 %cq, label %qbody, label %exit

qbody:
  %blk   = add i32 %blk0, %j ; 0..255 block within 8192
  %el    = shl i32 %blk, 5
  %el_i  = add i32 %el, %lane
  %el64  = zext i32 %el_i to i64
  %loc_i = and i32 %el_i, 2047

  %plxi  = getelementptr inbounds [2048 x float], ptr addrspace(3) @lds_hc_x, i32 0, i32 %loc_i
  %pwi   = getelementptr inbounds float, ptr addrspace(1) %w_norm, i64 %el64
  %pxo   = getelementptr inbounds half,  ptr addrspace(1) %out_xn, i64 %el64
  %pio   = getelementptr inbounds i8,    ptr addrspace(1) %out_i8, i64 %el64

  %xv    = load float, ptr addrspace(3) %plxi, align 4
  %wv    = load float, ptr addrspace(1) %pwi, align 4
  %nx    = fmul float %xv, %inv
  %yv    = fmul float %nx, %wv
  %has_xn = icmp ne ptr addrspace(1) %out_xn_all, null
  br i1 %has_xn, label %st_xn, label %chk_q8
st_xn:
  %xn_f32 = icmp eq ptr addrspace(1) %out_i8_all, null
  br i1 %xn_f32, label %st_xnf, label %st_xnh
st_xnf:
  %out_xnf = getelementptr inbounds float, ptr addrspace(1) %out_xn_all, i64 %b8k
  %pxof  = getelementptr inbounds float, ptr addrspace(1) %out_xnf, i64 %el64
  store float %yv, ptr addrspace(1) %pxof, align 4
  br label %chk_q8
st_xnh:
  %yvh   = fptrunc float %yv to half
  store half %yvh, ptr addrspace(1) %pxo, align 2
  br label %chk_q8
chk_q8:
  %skip_q8 = icmp eq ptr addrspace(1) %out_sc_all, null
  br i1 %skip_q8, label %qnext, label %do_q8
do_q8:

  %av    = call float @llvm.fabs.f32(float %yv)
  %amx   = call float @w32_max(float %av)
  %sc    = fdiv float %amx, 127.0
  %gt0   = fcmp ogt float %amx, 0.0
  %isc   = fdiv float 127.0, %amx
  %iscl  = select i1 %gt0, float %isc, float 0.0
  %qf0   = fmul float %yv, %iscl
  %qfr   = call float @llvm.rint.f32(float %qf0)
  %qcl1  = call float @llvm.minnum.f32(float %qfr, float 127.0)
  %qcl2  = call float @llvm.maxnum.f32(float %qcl1, float -127.0)
  %qi32  = fptosi float %qcl2 to i32
  %qi8   = trunc i32 %qi32 to i8
  store i8 %qi8, ptr addrspace(1) %pio, align 1
  br i1 %is_l0, label %wr_sc, label %qnext

wr_sc:
  %blk64 = zext i32 %blk to i64
  %pso   = getelementptr inbounds float, ptr addrspace(1) %out_sc, i64 %blk64
  store float %sc, ptr addrspace(1) %pso, align 4
  br label %qnext

qnext:
  %j_n = add i32 %j, 1
  br label %qloop

exit:
  ret void
}

; ---------- 47. Single-Dispatch F32 Row-1 Batch Dot (Shared-Expert Gate Scalar, replaces 2,560 launches with 40!) ----------
; Grid: B * 32, WG = 32
define amdgpu_kernel void @gemv_f32_row1_batch_w32(
    ptr addrspace(1) noalias readonly %w_f32,
    ptr addrspace(1) noalias readonly %x_batch,
    ptr addrspace(1) noalias writeonly %y_out,
    i32 %K) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x() ; 0..31
  %b    = call i32 @llvm.amdgcn.workgroup.id.x(); 0..B-1
  %b64  = zext i32 %b to i64
  %K64  = zext i32 %K to i64
  %xo   = mul i64 %b64, %K64
  %xp   = getelementptr inbounds float, ptr addrspace(1) %x_batch, i64 %xo
  %i0   = shl i32 %lane, 2
  br label %loop

loop:
  %i   = phi i32 [ %i0, %entry ], [ %i_n, %body ]
  %acc = phi float [ 0.0, %entry ], [ %acc_n, %body ]
  %c   = icmp ult i32 %i, %K
  br i1 %c, label %body, label %done

body:
  %i64   = zext i32 %i to i64
  %pw    = getelementptr inbounds float, ptr addrspace(1) %w_f32, i64 %i64
  %px    = getelementptr inbounds float, ptr addrspace(1) %xp, i64 %i64
  %wv    = load <4 x float>, ptr addrspace(1) %pw, align 16
  %xv    = load <4 x float>, ptr addrspace(1) %px, align 16
  %p     = fmul <4 x float> %wv, %xv
  %e0    = extractelement <4 x float> %p, i32 0
  %e1    = extractelement <4 x float> %p, i32 1
  %e2    = extractelement <4 x float> %p, i32 2
  %e3    = extractelement <4 x float> %p, i32 3
  %s01   = fadd float %e0, %e1
  %s23   = fadd float %e2, %e3
  %st    = fadd float %s01, %s23
  %acc_n = fadd float %acc, %st
  %i_n   = add i32 %i, 128
  br label %loop

done:
  %tot = call float @w32_sum(float %acc)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %wr, label %exit

wr:
  %py = getelementptr inbounds float, ptr addrspace(1) %y_out, i64 %b64
  store float %tot, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; ---------- 48. Batched Split-K QSA Verify (1 parallel dispatch for all B<=8 tokens! Cuts 160 launches -> 20!) ----------
; Stage 1: Grid = (B * 16 * n_splits) * 32, WG = 32

; ---------- 48b. Exp D1b: 8-Head GQA x 4-Token Shared-FP16-LDS Tile-8 Online-Softmax Flash-Decoding! ----------
; Grid: (n_bg * 2 * n_splits) * 256, WG: 256 (8 Wave32s = all 8 GQA Q-heads sharing 1 KV head!)
; 8 KiB FP16 LDS (2x less LDS, 1x ds_load_b128/tok), Tile-8 Online Softmax (8x fewer exp & o-rescales!), <128 VGPRs!
@gqa8_k_lds = internal addrspace(3) global [16 x [256 x half]] undef, align 16
@gqa8_v_lds = internal addrspace(3) global [16 x [256 x half]] undef, align 16

define internal float @gqa8_score_k(
    i32 %j, i32 %tb, i32 %n_j, i32 %b, i32 %base_seq_len, i32 %branch_split, i1 %all_ok,
    i32 %l8, <4 x float> %q0, <4 x float> %q1) alwaysinline {
entry:
  %in_j = icmp ult i32 %j, %n_j
  br i1 %all_ok, label %do_dot, label %chk_v
chk_v:
  %t_cur = add i32 %tb, %j
  %tv    = call i1 @gqa8_tok_valid(i32 %t_cur, i32 %b, i32 %base_seq_len, i32 %branch_split)
  %ok    = and i1 %in_j, %tv
  br i1 %ok, label %do_dot, label %ret_neg
do_dot:
  %pk  = getelementptr inbounds [16 x [256 x half]], ptr addrspace(3) @gqa8_k_lds, i32 0, i32 %j, i32 %l8
  %kh8 = load <8 x half>, ptr addrspace(3) %pk, align 16
  %kh0 = shufflevector <8 x half> %kh8, <8 x half> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %kh1 = shufflevector <8 x half> %kh8, <8 x half> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %k0  = fpext <4 x half> %kh0 to <4 x float>
  %k1  = fpext <4 x half> %kh1 to <4 x float>
  %d0  = fmul <4 x float> %q0, %k0
  %ds  = call <4 x float> @llvm.fma.v4f32(<4 x float> %q1, <4 x float> %k1, <4 x float> %d0)
  %e0  = extractelement <4 x float> %ds, i32 0
  %e1  = extractelement <4 x float> %ds, i32 1
  %e2  = extractelement <4 x float> %ds, i32 2
  %e3  = extractelement <4 x float> %ds, i32 3
  %s01 = fadd float %e0, %e1
  %s23 = fadd float %e2, %e3
  %dl  = fadd float %s01, %s23
  %dot = call float @w32_sum(float %dl)
  %sc  = fmul float %dot, 0.0625
  ret float %sc
ret_neg:
  ret float 0xC630000000000000
}

define internal { <4 x float>, <4 x float>, float } @gqa8_acc_v(
    <4 x float> %o0, <4 x float> %o1, float %l, float %s, float %mn, i32 %j, i32 %l8) alwaysinline {
entry:
  %vld = fcmp ogt float %s, 0xC620000000000000
  br i1 %vld, label %do_v, label %skip
do_v:
  %ds  = fsub float %s, %mn
  %p   = call float @fast_exp(float %ds)
  %ln  = fadd float %l, %p
  %pv0 = insertelement <4 x float> undef, float %p, i32 0
  %pv  = shufflevector <4 x float> %pv0, <4 x float> undef, <4 x i32> zeroinitializer
  %pv_p = getelementptr inbounds [16 x [256 x half]], ptr addrspace(3) @gqa8_v_lds, i32 0, i32 %j, i32 %l8
  %vh8 = load <8 x half>, ptr addrspace(3) %pv_p, align 16
  %vh0 = shufflevector <8 x half> %vh8, <8 x half> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %vh1 = shufflevector <8 x half> %vh8, <8 x half> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %v0  = fpext <4 x half> %vh0 to <4 x float>
  %v1  = fpext <4 x half> %vh1 to <4 x float>
  %o0n = call <4 x float> @llvm.fma.v4f32(<4 x float> %v0, <4 x float> %pv, <4 x float> %o0)
  %o1n = call <4 x float> @llvm.fma.v4f32(<4 x float> %v1, <4 x float> %pv, <4 x float> %o1)
  br label %done
skip:
  br label %done
done:
  %ro0 = phi <4 x float> [ %o0n, %do_v ], [ %o0, %skip ]
  %ro1 = phi <4 x float> [ %o1n, %do_v ], [ %o1, %skip ]
  %rl  = phi float [ %ln, %do_v ], [ %l, %skip ]
  %r0  = insertvalue { <4 x float>, <4 x float>, float } undef, <4 x float> %ro0, 0
  %r1  = insertvalue { <4 x float>, <4 x float>, float } %r0,   <4 x float> %ro1, 1
  %r2  = insertvalue { <4 x float>, <4 x float>, float } %r1,   float %rl, 2
  ret { <4 x float>, <4 x float>, float } %r2
}

define internal { <4 x float>, <4 x float>, float, float } @gqa8_tile8_upd(
    <4 x float> %o0_in, <4 x float> %o1_in, float %m_in, float %l_in,
    <4 x float> %q0, <4 x float> %q1,
    i32 %tb, i32 %n_j, i32 %b, i32 %base_seq_len, i32 %branch_split, i1 %all_ok, i32 %l8) alwaysinline {
entry:
  br label %jloop
jloop:
  %j  = phi i32 [ 0, %entry ], [ %jn, %jnext ]
  %o0 = phi <4 x float> [ %o0_in, %entry ], [ %o0n, %jnext ]
  %o1 = phi <4 x float> [ %o1_in, %entry ], [ %o1n, %jnext ]
  %m  = phi float [ %m_in, %entry ], [ %mn, %jnext ]
  %l  = phi float [ %l_in, %entry ], [ %ln, %jnext ]
  %cj = icmp ult i32 %j, %n_j
  br i1 %cj, label %jbody, label %done
jbody:
  %sc = call float @gqa8_score_k(i32 %j, i32 %tb, i32 %n_j, i32 %b, i32 %base_seq_len, i32 %branch_split, i1 %all_ok, i32 %l8, <4 x float> %q0, <4 x float> %q1)
  %ok = fcmp ogt float %sc, 0xC620000000000000
  br i1 %ok, label %jupd, label %jnext
jupd:
  %m_new = call float @llvm.maxnum.f32(float %m, float %sc)
  %has_m = fcmp ogt float %m, 0xC620000000000000
  %dm    = fsub float %m, %m_new
  %a0    = call float @fast_exp(float %dm)
  %alp   = select i1 %has_m, float %a0, float 0.0
  %av0   = insertelement <4 x float> undef, float %alp, i32 0
  %av    = shufflevector <4 x float> %av0, <4 x float> undef, <4 x i32> zeroinitializer
  %o0s   = fmul <4 x float> %o0, %av
  %o1s   = fmul <4 x float> %o1, %av
  %ls    = fmul float %l, %alp
  %acc   = call { <4 x float>, <4 x float>, float } @gqa8_acc_v(<4 x float> %o0s, <4 x float> %o1s, float %ls, float %sc, float %m_new, i32 %j, i32 %l8)
  %u0    = extractvalue { <4 x float>, <4 x float>, float } %acc, 0
  %u1    = extractvalue { <4 x float>, <4 x float>, float } %acc, 1
  %ul    = extractvalue { <4 x float>, <4 x float>, float } %acc, 2
  br label %jnext
jnext:
  %o0n = phi <4 x float> [ %o0, %jbody ], [ %u0, %jupd ]
  %o1n = phi <4 x float> [ %o1, %jbody ], [ %u1, %jupd ]
  %mn  = phi float [ %m, %jbody ], [ %m_new, %jupd ]
  %ln  = phi float [ %l, %jbody ], [ %ul, %jupd ]
  %jn  = add i32 %j, 1
  br label %jloop
done:
  %r0 = insertvalue { <4 x float>, <4 x float>, float, float } undef, <4 x float> %o0, 0
  %r1 = insertvalue { <4 x float>, <4 x float>, float, float } %r0,   <4 x float> %o1, 1
  %r2 = insertvalue { <4 x float>, <4 x float>, float, float } %r1,   float %m, 2
  %r3 = insertvalue { <4 x float>, <4 x float>, float, float } %r2,   float %l, 3
  ret { <4 x float>, <4 x float>, float, float } %r3
}

define internal i1 @gqa8_tok_valid(i32 %t, i32 %b, i32 %base_seq_len, i32 %branch_split) alwaysinline {
  %seq_b = add i32 %base_seq_len, %b
  %lt_s  = icmp ult i32 %t, %seq_b
  %bs_on = icmp ne i32 %branch_split, 0
  %ge_bs = icmp uge i32 %b, %branch_split
  %is_br = and i1 %bs_on, %ge_bs
  %ge_lo = icmp uge i32 %t, %base_seq_len
  %bs_m1 = sub i32 %branch_split, 1
  %m_hi  = add i32 %base_seq_len, %bs_m1
  %lt_hi = icmp ult i32 %t, %m_hi
  %in_sk = and i1 %ge_lo, %lt_hi
  %do_sk = and i1 %is_br, %in_sk
  %not_s = xor i1 %do_sk, true
  %res   = and i1 %lt_s, %not_s
  ret i1 %res
}

define internal void @gqa8_store_tok(
    ptr addrspace(1) %part_m, ptr addrspace(1) %part_l, ptr addrspace(1) %part_o,
    <4 x float> %o0, <4 x float> %o1, float %m, float %l,
    i32 %b, i32 %h, i32 %sp, i32 %n_splits, i64 %l8_64, i1 %is0) alwaysinline {
entry:
  %b16    = shl i32 %b, 4
  %bh     = add i32 %b16, %h
  %slot32 = mul i32 %bh, %n_splits
  %idx32  = add i32 %slot32, %sp
  %idx64  = zext i32 %idx32 to i64
  %o256   = shl i64 %idx64, 8
  %po_off = add i64 %o256, %l8_64
  %po0    = getelementptr inbounds float, ptr addrspace(1) %part_o, i64 %po_off
  %po1    = getelementptr inbounds float, ptr addrspace(1) %po0, i64 4
  store <4 x float> %o0, ptr addrspace(1) %po0, align 16
  store <4 x float> %o1, ptr addrspace(1) %po1, align 16
  br i1 %is0, label %wml, label %done
wml:
  %pm = getelementptr inbounds float, ptr addrspace(1) %part_m, i64 %idx64
  %pl = getelementptr inbounds float, ptr addrspace(1) %part_l, i64 %idx64
  store float %m, ptr addrspace(1) %pm, align 4
  store float %l, ptr addrspace(1) %pl, align 4
  br label %done
done:
  ret void
}

define internal void @gqa8_load_kv_slot(
    ptr addrspace(1) %k_cache, ptr addrspace(1) %v_cache,
    ptr addrspace(1) %k_sc, ptr addrspace(1) %v_sc,
    ptr addrspace(1) %page_table,
    i32 %t_ld, i32 %t_end, i64 %kvh256, i64 %kvh64, i64 %l8_64, i32 %lds_slot, i32 %l8) alwaysinline {
entry:
  %ok = icmp ult i32 %t_ld, %t_end
  br i1 %ok, label %do_ld, label %done
do_ld:
  %pg_l  = lshr i32 %t_ld, 4
  %pg64  = zext i32 %pg_l to i64
  %ppg   = getelementptr inbounds i32, ptr addrspace(1) %page_table, i64 %pg64
  %phys  = load i32, ptr addrspace(1) %ppg, align 4
  %ph16  = shl i32 %phys, 4
  %tinp  = and i32 %t_ld, 15
  %pslot = or i32 %ph16, %tinp
  %t64   = zext i32 %pslot to i64
  %t512  = shl i64 %t64, 9
  %kv_b  = add i64 %t512, %kvh256
  %kv_o  = add i64 %kv_b, %l8_64
  %lk_w  = getelementptr inbounds [16 x [256 x half]], ptr addrspace(3) @gqa8_k_lds, i32 0, i32 %lds_slot, i32 %l8
  %lv_w  = getelementptr inbounds [16 x [256 x half]], ptr addrspace(3) @gqa8_v_lds, i32 0, i32 %lds_slot, i32 %l8
  %sci   = ptrtoint ptr addrspace(1) %k_sc to i64
  %is_q  = icmp ne i64 %sci, 0
  br i1 %is_q, label %ld_q, label %ld_f16
ld_f16:
  %pk_g  = getelementptr inbounds half, ptr addrspace(1) %k_cache, i64 %kv_o
  %pv_g  = getelementptr inbounds half, ptr addrspace(1) %v_cache, i64 %kv_o
  %kh_d  = load <8 x half>, ptr addrspace(1) %pk_g, align 16
  %vh_d  = load <8 x half>, ptr addrspace(1) %pv_g, align 16
  store <8 x half> %kh_d, ptr addrspace(3) %lk_w, align 16
  store <8 x half> %vh_d, ptr addrspace(3) %lv_w, align 16
  br label %done
ld_q:
  %sc_i0 = shl i64 %t64, 1
  %sc_id = or i64 %sc_i0, %kvh64
  %kp_r  = call { <4 x float>, <4 x float> } @kv_load8_f32(ptr addrspace(1) %k_cache, ptr addrspace(1) %k_sc, i64 %kv_o, i64 %sc_id)
  %vp_r  = call { <4 x float>, <4 x float> } @kv_load8_f32(ptr addrspace(1) %v_cache, ptr addrspace(1) %v_sc, i64 %kv_o, i64 %sc_id)
  %k0_l  = extractvalue { <4 x float>, <4 x float> } %kp_r, 0
  %k1_l  = extractvalue { <4 x float>, <4 x float> } %kp_r, 1
  %v0_l  = extractvalue { <4 x float>, <4 x float> } %vp_r, 0
  %v1_l  = extractvalue { <4 x float>, <4 x float> } %vp_r, 1
  %k0_h  = fptrunc <4 x float> %k0_l to <4 x half>
  %k1_h  = fptrunc <4 x float> %k1_l to <4 x half>
  %v0_h  = fptrunc <4 x float> %v0_l to <4 x half>
  %v1_h  = fptrunc <4 x float> %v1_l to <4 x half>
  %kh_w  = shufflevector <4 x half> %k0_h, <4 x half> %k1_h, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %vh_w  = shufflevector <4 x half> %v0_h, <4 x half> %v1_h, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  store <8 x half> %kh_w, ptr addrspace(3) %lk_w, align 16
  store <8 x half> %vh_w, ptr addrspace(3) %lv_w, align 16
  br label %done
done:
  ret void
}

define internal <8 x half> @gqa8_load_q_f16(ptr addrspace(1) %q_in_all, i32 %b, i64 %qh_off) alwaysinline {
  %b64  = zext i32 %b to i64
  %b4k  = shl i64 %b64, 12
  %qo   = add i64 %b4k, %qh_off
  %pq0  = getelementptr inbounds float, ptr addrspace(1) %q_in_all, i64 %qo
  %pq1  = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 4
  %qa   = load <4 x float>, ptr addrspace(1) %pq0, align 16
  %qb   = load <4 x float>, ptr addrspace(1) %pq1, align 16
  %sa   = fmul <4 x float> %qa, <float 0.0625, float 0.0625, float 0.0625, float 0.0625>
  %sb   = fmul <4 x float> %qb, <float 0.0625, float 0.0625, float 0.0625, float 0.0625>
  %ha   = fptrunc <4 x float> %sa to <4 x half>
  %hb   = fptrunc <4 x float> %sb to <4 x half>
  %h8   = shufflevector <4 x half> %ha, <4 x half> %hb, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  ret <8 x half> %h8
}

define internal float @gqa8_score_k_f16(
    i32 %j_lds, i32 %j_rel, i32 %tb, i32 %n_j, i32 %b, i32 %base_seq_len, i32 %branch_split, i1 %all_ok,
    i32 %l8, <8 x half> %qh) alwaysinline {
entry:
  %in_j = icmp ult i32 %j_rel, %n_j
  br i1 %all_ok, label %do_dot, label %chk_v
chk_v:
  %t_cur = add i32 %tb, %j_rel
  %tv    = call i1 @gqa8_tok_valid(i32 %t_cur, i32 %b, i32 %base_seq_len, i32 %branch_split)
  %ok    = and i1 %in_j, %tv
  br i1 %ok, label %do_dot, label %ret_neg
do_dot:
  %pk  = getelementptr inbounds [16 x [256 x half]], ptr addrspace(3) @gqa8_k_lds, i32 0, i32 %j_lds, i32 %l8
  %kh8 = load <8 x half>, ptr addrspace(3) %pk, align 16
  %q01 = shufflevector <8 x half> %qh,  <8 x half> undef, <2 x i32> <i32 0, i32 1>
  %q23 = shufflevector <8 x half> %qh,  <8 x half> undef, <2 x i32> <i32 2, i32 3>
  %q45 = shufflevector <8 x half> %qh,  <8 x half> undef, <2 x i32> <i32 4, i32 5>
  %q67 = shufflevector <8 x half> %qh,  <8 x half> undef, <2 x i32> <i32 6, i32 7>
  %k01 = shufflevector <8 x half> %kh8, <8 x half> undef, <2 x i32> <i32 0, i32 1>
  %k23 = shufflevector <8 x half> %kh8, <8 x half> undef, <2 x i32> <i32 2, i32 3>
  %k45 = shufflevector <8 x half> %kh8, <8 x half> undef, <2 x i32> <i32 4, i32 5>
  %k67 = shufflevector <8 x half> %kh8, <8 x half> undef, <2 x i32> <i32 6, i32 7>
  %d0  = call float @llvm.amdgcn.fdot2(<2 x half> %q01, <2 x half> %k01, float 0.0, i1 false)
  %d1  = call float @llvm.amdgcn.fdot2(<2 x half> %q23, <2 x half> %k23, float %d0, i1 false)
  %d2  = call float @llvm.amdgcn.fdot2(<2 x half> %q45, <2 x half> %k45, float %d1, i1 false)
  %d3  = call float @llvm.amdgcn.fdot2(<2 x half> %q67, <2 x half> %k67, float %d2, i1 false)
  %dot = call float @w32_sum(float %d3)
  ret float %dot
ret_neg:
  ret float 0xC630000000000000
}

define internal { <4 x float>, <4 x float>, float, float } @gqa8_tile8_upd_f16(
    <4 x float> %o0_in, <4 x float> %o1_in, float %m_in, float %l_in,
    <8 x half> %qh,
    i32 %j_base, i32 %tb, i32 %n_j, i32 %b, i32 %base_seq_len, i32 %branch_split, i1 %all_ok, i32 %l8) alwaysinline {
entry:
  br label %jloop
jloop:
  %j  = phi i32 [ 0, %entry ], [ %jn, %jnext ]
  %o0 = phi <4 x float> [ %o0_in, %entry ], [ %o0n, %jnext ]
  %o1 = phi <4 x float> [ %o1_in, %entry ], [ %o1n, %jnext ]
  %m  = phi float [ %m_in, %entry ], [ %mn, %jnext ]
  %l  = phi float [ %l_in, %entry ], [ %ln, %jnext ]
  %cj = icmp ult i32 %j, %n_j
  br i1 %cj, label %jbody, label %done
jbody:
  %jl = add i32 %j_base, %j
  %sc = call float @gqa8_score_k_f16(i32 %jl, i32 %j, i32 %tb, i32 %n_j, i32 %b, i32 %base_seq_len, i32 %branch_split, i1 %all_ok, i32 %l8, <8 x half> %qh)
  %ok = fcmp ogt float %sc, 0xC620000000000000
  br i1 %ok, label %jupd, label %jnext
jupd:
  %m_new = call float @llvm.maxnum.f32(float %m, float %sc)
  %has_m = fcmp ogt float %m, 0xC620000000000000
  %dm    = fsub float %m, %m_new
  %a0    = call float @fast_exp(float %dm)
  %alp   = select i1 %has_m, float %a0, float 0.0
  %av0   = insertelement <4 x float> undef, float %alp, i32 0
  %av    = shufflevector <4 x float> %av0, <4 x float> undef, <4 x i32> zeroinitializer
  %o0s   = fmul <4 x float> %o0, %av
  %o1s   = fmul <4 x float> %o1, %av
  %ls    = fmul float %l, %alp
  %acc   = call { <4 x float>, <4 x float>, float } @gqa8_acc_v(<4 x float> %o0s, <4 x float> %o1s, float %ls, float %sc, float %m_new, i32 %jl, i32 %l8)
  %u0    = extractvalue { <4 x float>, <4 x float>, float } %acc, 0
  %u1    = extractvalue { <4 x float>, <4 x float>, float } %acc, 1
  %ul    = extractvalue { <4 x float>, <4 x float>, float } %acc, 2
  br label %jnext
jnext:
  %o0n = phi <4 x float> [ %o0, %jbody ], [ %u0, %jupd ]
  %o1n = phi <4 x float> [ %o1, %jbody ], [ %u1, %jupd ]
  %mn  = phi float [ %m, %jbody ], [ %m_new, %jupd ]
  %ln  = phi float [ %l, %jbody ], [ %ul, %jupd ]
  %jn  = add i32 %j, 1
  br label %jloop
done:
  %r0 = insertvalue { <4 x float>, <4 x float>, float, float } undef, <4 x float> %o0, 0
  %r1 = insertvalue { <4 x float>, <4 x float>, float, float } %r0,   <4 x float> %o1, 1
  %r2 = insertvalue { <4 x float>, <4 x float>, float, float } %r1,   float %m, 2
  %r3 = insertvalue { <4 x float>, <4 x float>, float, float } %r2,   float %l, 3
  ret { <4 x float>, <4 x float>, float, float } %r3
}

; v3: 8-Head GQA x 4-Token Batch (<=104 VGPRs full occupancy!) x MALL-Adjacent bg Ordering x 16-KV-Tile fdot2!
define amdgpu_kernel void @qsa_gqa8_splitk_batch_w32(
    ptr addrspace(1) noalias readonly %q_in_all, ; [B, 16, 256]
    ptr addrspace(1) noalias readonly %k_cache,  ; [num_pages*16, 2, 256] FP16/Q8/Q4 Paged KV
    ptr addrspace(1) noalias readonly %v_cache,  ; [num_pages*16, 2, 256] FP16/Q8/Q4 Paged KV
    ptr addrspace(1) noalias readonly %k_sc,
    ptr addrspace(1) noalias readonly %v_sc,
    ptr addrspace(1) noalias readonly %page_table,; [max_pages] i32
    ptr addrspace(1) noalias writeonly %part_m,  ; [B, 16, n_splits]
    ptr addrspace(1) noalias writeonly %part_l,  ; [B, 16, n_splits]
    ptr addrspace(1) noalias writeonly %part_o,  ; [B, 16, n_splits, 256]
    i32 %base_seq_len,
    i32 %n_splits,
    i32 %branch_split,
    i32 %B) #2 {
entry:
  %tid    = call i32 @llvm.amdgcn.workitem.id.x() ; 0..255
  %gid    = call i32 @llvm.amdgcn.workgroup.id.x(); 0..(n_bg * 2 * n_splits - 1)
  %wave   = lshr i32 %tid, 5                      ; 0..7 (all 8 GQA Q-heads!)
  %lane   = and i32 %tid, 31
  %l8     = shl i32 %lane, 3
  %l8_64  = zext i32 %l8 to i64
  %is0    = icmp eq i32 %lane, 0

  ; MALL-adjacent ordering: gid = ((kvh * n_splits) + sp) * n_bg + bg -> bg=0 and bg=1 hit SAME KV split in MALL!
  %Bp3    = add i32 %B, 3
  %n_bg   = lshr i32 %Bp3, 2
  %bg     = urem i32 %gid, %n_bg
  %ks_id  = udiv i32 %gid, %n_bg
  %kvh    = udiv i32 %ks_id, %n_splits            ; 0 or 1
  %sp     = urem i32 %ks_id, %n_splits            ; 0..n_splits-1
  %b0     = shl i32 %bg, 2                        ; bg * 4
  %b1     = add i32 %b0, 1
  %b2     = add i32 %b0, 2
  %b3     = add i32 %b0, 3

  %kvh8   = shl i32 %kvh, 3
  %h      = add i32 %kvh8, %wave                  ; 0..15
  %h64    = zext i32 %h to i64
  %h256   = shl i64 %h64, 8
  %kvh64  = zext i32 %kvh to i64
  %kvh256 = shl i64 %kvh64, 8

  %Bm1    = sub i32 %B, 1
  %qh_off = add i64 %h256, %l8_64
  %has1   = icmp ult i32 %b1, %B
  %has2   = icmp ult i32 %b2, %B
  %has3   = icmp ult i32 %b3, %B
  %b1_cl  = select i1 %has1, i32 %b1, i32 %Bm1
  %b2_cl  = select i1 %has2, i32 %b2, i32 %Bm1
  %b3_cl  = select i1 %has3, i32 %b3, i32 %Bm1

  %q0     = call <8 x half> @gqa8_load_q_f16(ptr addrspace(1) %q_in_all, i32 %b0, i64 %qh_off)
  %q1     = call <8 x half> @gqa8_load_q_f16(ptr addrspace(1) %q_in_all, i32 %b1_cl, i64 %qh_off)
  %q2     = call <8 x half> @gqa8_load_q_f16(ptr addrspace(1) %q_in_all, i32 %b2_cl, i64 %qh_off)
  %q3     = call <8 x half> @gqa8_load_q_f16(ptr addrspace(1) %q_in_all, i32 %b3_cl, i64 %qh_off)

  ; Use SAME max_seq = base_seq_len + B - 1 across ALL bg so bg=0 and bg=1 scan IDENTICAL KV split ranges in lockstep!
  %max_seq = add i32 %base_seq_len, %Bm1
  %ns_m1   = sub i32 %n_splits, 1
  %sl_add  = add i32 %max_seq, %ns_m1
  %chunk   = udiv i32 %sl_add, %n_splits
  %t_start = mul i32 %sp, %chunk
  %t_end0  = add i32 %t_start, %chunk
  %lt_end  = icmp ult i32 %t_end0, %max_seq
  %t_end   = select i1 %lt_end, i32 %t_end0, i32 %max_seq
  %w_p8    = add i32 %wave, 8
  br label %tb_loop

tb_loop:
  %tb  = phi i32 [ %t_start, %entry ], [ %tb_n, %tb_next ]
  %o0a = phi <4 x float> [ zeroinitializer, %entry ], [ %n0a, %tb_next ]
  %o0b = phi <4 x float> [ zeroinitializer, %entry ], [ %n0b, %tb_next ]
  %m0  = phi float [ 0xFFF0000000000000, %entry ], [ %nm0, %tb_next ]
  %l0  = phi float [ 0.0, %entry ], [ %nl0, %tb_next ]
  %o1a = phi <4 x float> [ zeroinitializer, %entry ], [ %n1a, %tb_next ]
  %o1b = phi <4 x float> [ zeroinitializer, %entry ], [ %n1b, %tb_next ]
  %m1  = phi float [ 0xFFF0000000000000, %entry ], [ %nm1, %tb_next ]
  %l1  = phi float [ 0.0, %entry ], [ %nl1, %tb_next ]
  %o2a = phi <4 x float> [ zeroinitializer, %entry ], [ %n2a, %tb_next ]
  %o2b = phi <4 x float> [ zeroinitializer, %entry ], [ %n2b, %tb_next ]
  %m2  = phi float [ 0xFFF0000000000000, %entry ], [ %nm2, %tb_next ]
  %l2  = phi float [ 0.0, %entry ], [ %nl2, %tb_next ]
  %o3a = phi <4 x float> [ zeroinitializer, %entry ], [ %n3a, %tb_next ]
  %o3b = phi <4 x float> [ zeroinitializer, %entry ], [ %n3b, %tb_next ]
  %m3  = phi float [ 0xFFF0000000000000, %entry ], [ %nm3, %tb_next ]
  %l3  = phi float [ 0.0, %entry ], [ %nl3, %tb_next ]
  %ctb = icmp ult i32 %tb, %t_end
  br i1 %ctb, label %kv_ld, label %store_all

kv_ld:
  %t_ld0 = add i32 %tb, %wave
  %t_ld1 = add i32 %tb, %w_p8
  call void @gqa8_load_kv_slot(ptr addrspace(1) %k_cache, ptr addrspace(1) %v_cache, ptr addrspace(1) %k_sc, ptr addrspace(1) %v_sc, ptr addrspace(1) %page_table, i32 %t_ld0, i32 %t_end, i64 %kvh256, i64 %kvh64, i64 %l8_64, i32 %wave, i32 %l8)
  call void @gqa8_load_kv_slot(ptr addrspace(1) %k_cache, ptr addrspace(1) %v_cache, ptr addrspace(1) %k_sc, ptr addrspace(1) %v_sc, ptr addrspace(1) %page_table, i32 %t_ld1, i32 %t_end, i64 %kvh256, i64 %kvh64, i64 %l8_64, i32 %w_p8, i32 %l8)
  call void @wg_barrier()
  br label %sub_body

sub_body:
  %so0a = phi <4 x float> [ %o0a, %kv_ld ]
  %so0b = phi <4 x float> [ %o0b, %kv_ld ]
  %sm0  = phi float [ %m0, %kv_ld ]
  %sl0  = phi float [ %l0, %kv_ld ]
  %so1a = phi <4 x float> [ %o1a, %kv_ld ]
  %so1b = phi <4 x float> [ %o1b, %kv_ld ]
  %sm1  = phi float [ %m1, %kv_ld ]
  %sl1  = phi float [ %l1, %kv_ld ]
  %so2a = phi <4 x float> [ %o2a, %kv_ld ]
  %so2b = phi <4 x float> [ %o2b, %kv_ld ]
  %sm2  = phi float [ %m2, %kv_ld ]
  %sl2  = phi float [ %l2, %kv_ld ]
  %so3a = phi <4 x float> [ %o3a, %kv_ld ]
  %so3b = phi <4 x float> [ %o3b, %kv_ld ]
  %sm3  = phi float [ %m3, %kv_ld ]
  %sl3  = phi float [ %l3, %kv_ld ]
  %j_base  = add i32 0, 0
  %tb_s    = add i32 %tb, 0
  %rem_k   = sub i32 %t_end, %tb
  %r_lt16  = icmp ult i32 %rem_k, 16
  %n_j     = select i1 %r_lt16, i32 %rem_k, i32 16
  %tb_p16  = add i32 %tb, 16
  %full_ok = icmp ule i32 %tb_p16, %base_seq_len
  %r_lt_n  = xor i1 %r_lt16, true
  %all_ok  = and i1 %full_ok, %r_lt_n

  %u0   = call { <4 x float>, <4 x float>, float, float } @gqa8_tile8_upd_f16(<4 x float> %so0a, <4 x float> %so0b, float %sm0, float %sl0, <8 x half> %q0, i32 %j_base, i32 %tb_s, i32 %n_j, i32 %b0, i32 %base_seq_len, i32 %branch_split, i1 %all_ok, i32 %l8)
  %sn0a = extractvalue { <4 x float>, <4 x float>, float, float } %u0, 0
  %sn0b = extractvalue { <4 x float>, <4 x float>, float, float } %u0, 1
  %smn0 = extractvalue { <4 x float>, <4 x float>, float, float } %u0, 2
  %sln0 = extractvalue { <4 x float>, <4 x float>, float, float } %u0, 3
  br i1 %has1, label %do_q1, label %sk_q1
do_q1:
  %u1  = call { <4 x float>, <4 x float>, float, float } @gqa8_tile8_upd_f16(<4 x float> %so1a, <4 x float> %so1b, float %sm1, float %sl1, <8 x half> %q1, i32 %j_base, i32 %tb_s, i32 %n_j, i32 %b1, i32 %base_seq_len, i32 %branch_split, i1 %all_ok, i32 %l8)
  %u1a = extractvalue { <4 x float>, <4 x float>, float, float } %u1, 0
  %u1b = extractvalue { <4 x float>, <4 x float>, float, float } %u1, 1
  %u1m = extractvalue { <4 x float>, <4 x float>, float, float } %u1, 2
  %u1l = extractvalue { <4 x float>, <4 x float>, float, float } %u1, 3
  br label %sk_q1
sk_q1:
  %sn1a = phi <4 x float> [ %u1a, %do_q1 ], [ %so1a, %sub_body ]
  %sn1b = phi <4 x float> [ %u1b, %do_q1 ], [ %so1b, %sub_body ]
  %smn1 = phi float [ %u1m, %do_q1 ], [ %sm1, %sub_body ]
  %sln1 = phi float [ %u1l, %do_q1 ], [ %sl1, %sub_body ]
  br i1 %has2, label %do_q2, label %sk_q2
do_q2:
  %u2  = call { <4 x float>, <4 x float>, float, float } @gqa8_tile8_upd_f16(<4 x float> %so2a, <4 x float> %so2b, float %sm2, float %sl2, <8 x half> %q2, i32 %j_base, i32 %tb_s, i32 %n_j, i32 %b2, i32 %base_seq_len, i32 %branch_split, i1 %all_ok, i32 %l8)
  %u2a = extractvalue { <4 x float>, <4 x float>, float, float } %u2, 0
  %u2b = extractvalue { <4 x float>, <4 x float>, float, float } %u2, 1
  %u2m = extractvalue { <4 x float>, <4 x float>, float, float } %u2, 2
  %u2l = extractvalue { <4 x float>, <4 x float>, float, float } %u2, 3
  br label %sk_q2
sk_q2:
  %sn2a = phi <4 x float> [ %u2a, %do_q2 ], [ %so2a, %sk_q1 ]
  %sn2b = phi <4 x float> [ %u2b, %do_q2 ], [ %so2b, %sk_q1 ]
  %smn2 = phi float [ %u2m, %do_q2 ], [ %sm2, %sk_q1 ]
  %sln2 = phi float [ %u2l, %do_q2 ], [ %sl2, %sk_q1 ]
  br i1 %has3, label %do_q3, label %sub_next
do_q3:
  %u3  = call { <4 x float>, <4 x float>, float, float } @gqa8_tile8_upd_f16(<4 x float> %so3a, <4 x float> %so3b, float %sm3, float %sl3, <8 x half> %q3, i32 %j_base, i32 %tb_s, i32 %n_j, i32 %b3, i32 %base_seq_len, i32 %branch_split, i1 %all_ok, i32 %l8)
  %u3a = extractvalue { <4 x float>, <4 x float>, float, float } %u3, 0
  %u3b = extractvalue { <4 x float>, <4 x float>, float, float } %u3, 1
  %u3m = extractvalue { <4 x float>, <4 x float>, float, float } %u3, 2
  %u3l = extractvalue { <4 x float>, <4 x float>, float, float } %u3, 3
  br label %sub_next

sub_next:
  %sn3a = phi <4 x float> [ %u3a, %do_q3 ], [ %so3a, %sk_q2 ]
  %sn3b = phi <4 x float> [ %u3b, %do_q3 ], [ %so3b, %sk_q2 ]
  %smn3 = phi float [ %u3m, %do_q3 ], [ %sm3, %sk_q2 ]
  %sln3 = phi float [ %u3l, %do_q3 ], [ %sl3, %sk_q2 ]
  br label %tb_next

tb_next:
  %n0a = phi <4 x float> [ %sn0a, %sub_next ]
  %n0b = phi <4 x float> [ %sn0b, %sub_next ]
  %nm0 = phi float [ %smn0, %sub_next ]
  %nl0 = phi float [ %sln0, %sub_next ]
  %n1a = phi <4 x float> [ %sn1a, %sub_next ]
  %n1b = phi <4 x float> [ %sn1b, %sub_next ]
  %nm1 = phi float [ %smn1, %sub_next ]
  %nl1 = phi float [ %sln1, %sub_next ]
  %n2a = phi <4 x float> [ %sn2a, %sub_next ]
  %n2b = phi <4 x float> [ %sn2b, %sub_next ]
  %nm2 = phi float [ %smn2, %sub_next ]
  %nl2 = phi float [ %sln2, %sub_next ]
  %n3a = phi <4 x float> [ %sn3a, %sub_next ]
  %n3b = phi <4 x float> [ %sn3b, %sub_next ]
  %nm3 = phi float [ %smn3, %sub_next ]
  %nl3 = phi float [ %sln3, %sub_next ]
  call void @wg_barrier()
  %tb_n = add i32 %tb, 16
  br label %tb_loop

store_all:
  call void @gqa8_store_tok(ptr addrspace(1) %part_m, ptr addrspace(1) %part_l, ptr addrspace(1) %part_o, <4 x float> %o0a, <4 x float> %o0b, float %m0, float %l0, i32 %b0, i32 %h, i32 %sp, i32 %n_splits, i64 %l8_64, i1 %is0)
  br i1 %has1, label %st1, label %exit
st1:
  call void @gqa8_store_tok(ptr addrspace(1) %part_m, ptr addrspace(1) %part_l, ptr addrspace(1) %part_o, <4 x float> %o1a, <4 x float> %o1b, float %m1, float %l1, i32 %b1, i32 %h, i32 %sp, i32 %n_splits, i64 %l8_64, i1 %is0)
  br i1 %has2, label %st2, label %exit
st2:
  call void @gqa8_store_tok(ptr addrspace(1) %part_m, ptr addrspace(1) %part_l, ptr addrspace(1) %part_o, <4 x float> %o2a, <4 x float> %o2b, float %m2, float %l2, i32 %b2, i32 %h, i32 %sp, i32 %n_splits, i64 %l8_64, i1 %is0)
  br i1 %has3, label %st3, label %exit
st3:
  call void @gqa8_store_tok(ptr addrspace(1) %part_m, ptr addrspace(1) %part_l, ptr addrspace(1) %part_o, <4 x float> %o3a, <4 x float> %o3b, float %m3, float %l3, i32 %b3, i32 %h, i32 %sp, i32 %n_splits, i64 %l8_64, i1 %is0)
  br label %exit
exit:
  ret void
}

; Stage 2: Grid = (B * 16) * 32, WG = 32
define amdgpu_kernel void @qsa_gqa_attn_reduce_batch_w32(
    ptr addrspace(1) noalias readonly %part_m,      ; [B, 16, n_splits]
    ptr addrspace(1) noalias readonly %part_l,      ; [B, 16, n_splits]
    ptr addrspace(1) noalias readonly %part_o,      ; [B, 16, n_splits, 256]
    ptr addrspace(1) noalias readonly %gate_in_all, ; [B, 16, 256]
    ptr addrspace(1) noalias writeonly %attn_out_all,; [B, 16, 256]
    i32 %n_splits) #1 {
entry:
  %lane   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid    = call i32 @llvm.amdgcn.workgroup.id.x() ; 0..(B*16-1)
  %gid64  = zext i32 %gid to i64
  %ns64   = zext i32 %n_splits to i64
  %ml_b   = mul i64 %gid64, %ns64
  %l8     = shl i32 %lane, 3
  %l8_64  = zext i32 %l8 to i64
  %g256   = shl i64 %gid64, 8
  %q_off  = add i64 %g256, %l8_64
  br label %m_loop

m_loop:
  %s0  = phi i32 [ 0, %entry ], [ %s0_n, %m_body ]
  %gm  = phi float [ 0xFFF0000000000000, %entry ], [ %gm_n, %m_body ]
  %cm  = icmp ult i32 %s0, %n_splits
  br i1 %cm, label %m_body, label %acc_loop

m_body:
  %s0_64 = zext i32 %s0 to i64
  %mi0   = add i64 %ml_b, %s0_64
  %pm0   = getelementptr inbounds float, ptr addrspace(1) %part_m, i64 %mi0
  %mv0   = load float, ptr addrspace(1) %pm0, align 4
  %gm_n  = call float @llvm.maxnum.f32(float %gm, float %mv0)
  %s0_n  = add i32 %s0, 1
  br label %m_loop

acc_loop:
  %s1  = phi i32 [ 0, %m_loop ], [ %s1_n, %acc_body ]
  %gl  = phi float [ 0.0, %m_loop ], [ %gl_n, %acc_body ]
  %o0  = phi <4 x float> [ zeroinitializer, %m_loop ], [ %o0_n, %acc_body ]
  %o1  = phi <4 x float> [ zeroinitializer, %m_loop ], [ %o1_n, %acc_body ]
  %ca  = icmp ult i32 %s1, %n_splits
  br i1 %ca, label %acc_body, label %finish

acc_body:
  %s1_64 = zext i32 %s1 to i64
  %mi1   = add i64 %ml_b, %s1_64
  %pm1   = getelementptr inbounds float, ptr addrspace(1) %part_m, i64 %mi1
  %pl1   = getelementptr inbounds float, ptr addrspace(1) %part_l, i64 %mi1
  %mv1   = load float, ptr addrspace(1) %pm1, align 4
  %lv1   = load float, ptr addrspace(1) %pl1, align 4
  %dm1   = fsub float %mv1, %gm
  %sc1   = call float @fast_exp(float %dm1)
  %gl_n  = call float @llvm.fma.f32(float %lv1, float %sc1, float %gl)

  %po_i0 = shl i64 %mi1, 8
  %po_i  = add i64 %po_i0, %l8_64
  %po0   = getelementptr inbounds float, ptr addrspace(1) %part_o, i64 %po_i
  %po1   = getelementptr inbounds float, ptr addrspace(1) %po0, i64 4
  %ov0   = load <4 x float>, ptr addrspace(1) %po0, align 16
  %ov1   = load <4 x float>, ptr addrspace(1) %po1, align 16
  %sv0   = insertelement <4 x float> undef, float %sc1, i32 0
  %sv    = shufflevector <4 x float> %sv0, <4 x float> undef, <4 x i32> zeroinitializer
  %p0    = fmul <4 x float> %ov0, %sv
  %p1    = fmul <4 x float> %ov1, %sv
  %o0_n  = fadd <4 x float> %o0, %p0
  %o1_n  = fadd <4 x float> %o1, %p1
  %s1_n  = add i32 %s1, 1
  br label %acc_loop

finish:
  %invl = call float @llvm.amdgcn.rcp.f32(float %gl)
  %il0  = insertelement <4 x float> undef, float %invl, i32 0
  %ilv  = shufflevector <4 x float> %il0, <4 x float> undef, <4 x i32> zeroinitializer
  %fo0  = fmul <4 x float> %o0, %ilv
  %fo1  = fmul <4 x float> %o1, %ilv

  %pg0  = getelementptr inbounds float, ptr addrspace(1) %gate_in_all, i64 %q_off
  %pg1  = getelementptr inbounds float, ptr addrspace(1) %pg0, i64 4
  %gv0  = load <4 x float>, ptr addrspace(1) %pg0, align 16
  %gv1  = load <4 x float>, ptr addrspace(1) %pg1, align 16

  %ge00 = extractelement <4 x float> %gv0, i32 0
  %sg00 = call float @sigmoid_f32(float %ge00)
  %ge01 = extractelement <4 x float> %gv0, i32 1
  %sg01 = call float @sigmoid_f32(float %ge01)
  %ge02 = extractelement <4 x float> %gv0, i32 2
  %sg02 = call float @sigmoid_f32(float %ge02)
  %ge03 = extractelement <4 x float> %gv0, i32 3
  %sg03 = call float @sigmoid_f32(float %ge03)
  %sgv0_0 = insertelement <4 x float> undef, float %sg00, i32 0
  %sgv0_1 = insertelement <4 x float> %sgv0_0, float %sg01, i32 1
  %sgv0_2 = insertelement <4 x float> %sgv0_1, float %sg02, i32 2
  %sgv0_3 = insertelement <4 x float> %sgv0_2, float %sg03, i32 3

  %ge10 = extractelement <4 x float> %gv1, i32 0
  %sg10 = call float @sigmoid_f32(float %ge10)
  %ge11 = extractelement <4 x float> %gv1, i32 1
  %sg11 = call float @sigmoid_f32(float %ge11)
  %ge12 = extractelement <4 x float> %gv1, i32 2
  %sg12 = call float @sigmoid_f32(float %ge12)
  %ge13 = extractelement <4 x float> %gv1, i32 3
  %sg13 = call float @sigmoid_f32(float %ge13)
  %sgv1_0 = insertelement <4 x float> undef, float %sg10, i32 0
  %sgv1_1 = insertelement <4 x float> %sgv1_0, float %sg11, i32 1
  %sgv1_2 = insertelement <4 x float> %sgv1_1, float %sg12, i32 2
  %sgv1_3 = insertelement <4 x float> %sgv1_2, float %sg13, i32 3

  %ro0 = fmul <4 x float> %fo0, %sgv0_3
  %ro1 = fmul <4 x float> %fo1, %sgv1_3
  %po0_f = getelementptr inbounds float, ptr addrspace(1) %attn_out_all, i64 %q_off
  %po1_f = getelementptr inbounds float, ptr addrspace(1) %po0_f, i64 4
  store <4 x float> %ro0, ptr addrspace(1) %po0_f, align 16
  store <4 x float> %ro1, ptr addrspace(1) %po1_f, align 16
  ret void
}

; ---------- 49. Fused Batched HC Lo/Inject + Per-32 Q8 Quantize (Eliminates 80 quant_q8 launches + e->x_rot!) ----------
; Grid: B * 256, WG = 256 (8 Wave32s = 8 Q8_32 blocks of 256!)
define amdgpu_kernel void @hc_lo_q8_batch_w32(
    ptr addrspace(1) %lo_inject_all,   ; [B, down_N]
    ptr addrspace(1) writeonly %out_i8,; [B, 256] int8
    ptr addrspace(1) writeonly %out_sc,; [B, 8] float
    i32 %down_N,
    i32 %has_inject) #2 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x() ; 0..255
  %b    = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5                      ; 0..7
  %lane = and i32 %tid, 31
  %b64  = zext i32 %b to i64
  %dn64 = zext i32 %down_N to i64
  %base = mul i64 %b64, %dn64
  %t64  = zext i32 %tid to i64
  %off  = add i64 %base, %t64
  %p    = getelementptr inbounds float, ptr addrspace(1) %lo_inject_all, i64 %off
  %v    = load float, ptr addrspace(1) %p, align 4
  %vs   = fmul float %v, 0.25
  %va   = call float @silu_f32(float %vs)

  %ib0  = shl i64 %b64, 8
  %ioff = add i64 %ib0, %t64
  %is_f32 = icmp eq ptr addrspace(1) %out_i8, null
  br i1 %is_f32, label %wr_f32, label %chk_f16

wr_f32:
  store float %va, ptr addrspace(1) %p, align 4
  br label %chk_inj

chk_f16:
  %is_f16 = icmp eq ptr addrspace(1) %out_sc, null
  br i1 %is_f16, label %wr_f16, label %do_q8_lo

wr_f16:
  %vah  = fptrunc float %va to half
  %pho  = getelementptr inbounds half, ptr addrspace(1) %out_i8, i64 %ioff
  store half %vah, ptr addrspace(1) %pho, align 2
  br label %chk_inj

do_q8_lo:
  %av   = call float @llvm.fabs.f32(float %va)
  %amx  = call float @w32_max(float %av)
  %sc   = fmul float %amx, 0x3F80204080000000
  %gt0  = fcmp ogt float %amx, 0.0
  %rcp  = call float @llvm.amdgcn.rcp.f32(float %amx)
  %isc  = fmul float 127.0, %rcp
  %iscl = select i1 %gt0, float %isc, float 0.0
  %qf0  = fmul float %va, %iscl
  %qfr  = call float @llvm.rint.f32(float %qf0)
  %qcl1 = call float @llvm.minnum.f32(float %qfr, float 127.0)
  %qcl2 = call float @llvm.maxnum.f32(float %qcl1, float -127.0)
  %qi32 = fptosi float %qcl2 to i32
  %qi8  = trunc i32 %qi32 to i8

  %pio  = getelementptr inbounds i8, ptr addrspace(1) %out_i8, i64 %ioff
  store i8 %qi8, ptr addrspace(1) %pio, align 1

  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %wr_sc, label %chk_inj

wr_sc:
  %sb0  = shl i64 %b64, 3
  %w64  = zext i32 %wave to i64
  %soff = add i64 %sb0, %w64
  %pso  = getelementptr inbounds float, ptr addrspace(1) %out_sc, i64 %soff
  store float %sc, ptr addrspace(1) %pso, align 4
  br label %chk_inj

chk_inj:
  %do_inj = icmp ne i32 %has_inject, 0
  %is_l4  = icmp ult i32 %tid, 4
  %both   = and i1 %do_inj, %is_l4
  br i1 %both, label %inj, label %done

inj:
  %iidx = add i64 %off, 256
  %pi   = getelementptr inbounds float, ptr addrspace(1) %lo_inject_all, i64 %iidx
  %vi   = load float, ptr addrspace(1) %pi, align 4
  %vis  = fmul float %vi, 0.25
  store float %vis, ptr addrspace(1) %pi, align 4
  br label %done

done:
  ret void
}

; ---------- 50. Stage 9A: In-Register FWHT128 Helper & 8-Lane Max (Zero LDS, Zero Barriers!) ----------
define internal fastcc <4 x float> @fwht128_vec4(<4 x float> %v, i32 %lane) alwaysinline {
  %a0 = extractelement <4 x float> %v, i32 0
  %a1 = extractelement <4 x float> %v, i32 1
  %a2 = extractelement <4 x float> %v, i32 2
  %a3 = extractelement <4 x float> %v, i32 3

  %b0 = fadd float %a0, %a1
  %b1 = fsub float %a0, %a1
  %b2 = fadd float %a2, %a3
  %b3 = fsub float %a2, %a3
  %c0 = fadd float %b0, %b2
  %c1 = fadd float %b1, %b3
  %c2 = fsub float %b0, %b2
  %c3 = fsub float %b1, %b3

  %m0 = and i32 %lane, 1
  %n0 = icmp ne i32 %m0, 0
  %p0_0 = call float @w32_xor(float %c0, i32 1055)
  %p0_1 = call float @w32_xor(float %c1, i32 1055)
  %p0_2 = call float @w32_xor(float %c2, i32 1055)
  %p0_3 = call float @w32_xor(float %c3, i32 1055)
  %d0a = fadd float %c0, %p0_0
  %d0s = fsub float %p0_0, %c0
  %d0  = select i1 %n0, float %d0s, float %d0a
  %d1a = fadd float %c1, %p0_1
  %d1s = fsub float %p0_1, %c1
  %d1  = select i1 %n0, float %d1s, float %d1a
  %d2a = fadd float %c2, %p0_2
  %d2s = fsub float %p0_2, %c2
  %d2  = select i1 %n0, float %d2s, float %d2a
  %d3a = fadd float %c3, %p0_3
  %d3s = fsub float %p0_3, %c3
  %d3  = select i1 %n0, float %d3s, float %d3a

  %m1 = and i32 %lane, 2
  %n1 = icmp ne i32 %m1, 0
  %p1_0 = call float @w32_xor(float %d0, i32 2079)
  %p1_1 = call float @w32_xor(float %d1, i32 2079)
  %p1_2 = call float @w32_xor(float %d2, i32 2079)
  %p1_3 = call float @w32_xor(float %d3, i32 2079)
  %e0a = fadd float %d0, %p1_0
  %e0s = fsub float %p1_0, %d0
  %e0  = select i1 %n1, float %e0s, float %e0a
  %e1a = fadd float %d1, %p1_1
  %e1s = fsub float %p1_1, %d1
  %e1  = select i1 %n1, float %e1s, float %e1a
  %e2a = fadd float %d2, %p1_2
  %e2s = fsub float %p1_2, %d2
  %e2  = select i1 %n1, float %e2s, float %e2a
  %e3a = fadd float %d3, %p1_3
  %e3s = fsub float %p1_3, %d3
  %e3  = select i1 %n1, float %e3s, float %e3a

  %m2 = and i32 %lane, 4
  %n2 = icmp ne i32 %m2, 0
  %p2_0 = call float @w32_xor(float %e0, i32 4127)
  %p2_1 = call float @w32_xor(float %e1, i32 4127)
  %p2_2 = call float @w32_xor(float %e2, i32 4127)
  %p2_3 = call float @w32_xor(float %e3, i32 4127)
  %f0a = fadd float %e0, %p2_0
  %f0s = fsub float %p2_0, %e0
  %f0  = select i1 %n2, float %f0s, float %f0a
  %f1a = fadd float %e1, %p2_1
  %f1s = fsub float %p2_1, %e1
  %f1  = select i1 %n2, float %f1s, float %f1a
  %f2a = fadd float %e2, %p2_2
  %f2s = fsub float %p2_2, %e2
  %f2  = select i1 %n2, float %f2s, float %f2a
  %f3a = fadd float %e3, %p2_3
  %f3s = fsub float %p2_3, %e3
  %f3  = select i1 %n2, float %f3s, float %f3a

  %m3 = and i32 %lane, 8
  %n3 = icmp ne i32 %m3, 0
  %p3_0 = call float @w32_xor(float %f0, i32 8223)
  %p3_1 = call float @w32_xor(float %f1, i32 8223)
  %p3_2 = call float @w32_xor(float %f2, i32 8223)
  %p3_3 = call float @w32_xor(float %f3, i32 8223)
  %g0a = fadd float %f0, %p3_0
  %g0s = fsub float %p3_0, %f0
  %g0  = select i1 %n3, float %g0s, float %g0a
  %g1a = fadd float %f1, %p3_1
  %g1s = fsub float %p3_1, %f1
  %g1  = select i1 %n3, float %g1s, float %g1a
  %g2a = fadd float %f2, %p3_2
  %g2s = fsub float %p3_2, %f2
  %g2  = select i1 %n3, float %g2s, float %g2a
  %g3a = fadd float %f3, %p3_3
  %g3s = fsub float %p3_3, %f3
  %g3  = select i1 %n3, float %g3s, float %g3a

  %m4 = and i32 %lane, 16
  %n4 = icmp ne i32 %m4, 0
  %p4_0 = call float @w32_xor16(float %g0)
  %p4_1 = call float @w32_xor16(float %g1)
  %p4_2 = call float @w32_xor16(float %g2)
  %p4_3 = call float @w32_xor16(float %g3)
  %h0a = fadd float %g0, %p4_0
  %h0s = fsub float %p4_0, %g0
  %h0  = select i1 %n4, float %h0s, float %h0a
  %h1a = fadd float %g1, %p4_1
  %h1s = fsub float %p4_1, %g1
  %h1  = select i1 %n4, float %h1s, float %h1a
  %h2a = fadd float %g2, %p4_2
  %h2s = fsub float %p4_2, %g2
  %h2  = select i1 %n4, float %h2s, float %h2a
  %h3a = fadd float %g3, %p4_3
  %h3s = fsub float %p4_3, %g3
  %h3  = select i1 %n4, float %h3s, float %h3a

  %o0 = fmul float %h0, 0x3FB6A09E60000000
  %o1 = fmul float %h1, 0x3FB6A09E60000000
  %o2 = fmul float %h2, 0x3FB6A09E60000000
  %o3 = fmul float %h3, 0x3FB6A09E60000000
  %r0 = insertelement <4 x float> undef, float %o0, i32 0
  %r1 = insertelement <4 x float> %r0,   float %o1, i32 1
  %r2 = insertelement <4 x float> %r1,   float %o2, i32 2
  %r3 = insertelement <4 x float> %r2,   float %o3, i32 3
  ret <4 x float> %r3
}

define internal fastcc float @w8_max(float %v) alwaysinline {
  %i0 = bitcast float %v to i32
  %s4 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i0, i32 4127) ; XOR 4
  %f4 = bitcast i32 %s4 to float
  %m4 = call float @llvm.maxnum.f32(float %v, float %f4)
  %i1 = bitcast float %m4 to i32
  %s2 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i1, i32 2079) ; XOR 2
  %f2 = bitcast i32 %s2 to float
  %m2 = call float @llvm.maxnum.f32(float %m4, float %f2)
  %i2 = bitcast float %m2 to i32
  %s1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i2, i32 1055) ; XOR 1
  %f1 = bitcast i32 %s1 to float
  %m1 = call float @llvm.maxnum.f32(float %m2, float %f1)
  ret float %m1
}


; ---------- 52. Fused FWHT(gate) + FWHT(up) + SwiGLU + FWHT(mid) + Per-32 Q8 Quantize (B>8, replaces 5 launches + 3.84 GB!) ----------
; Grid: (B * 8 * 4) * 32, WG = 32 (4 contiguous Q8_32 blocks per Wave32: lanes 0..7, 8..15, 16..23, 24..31!)
define amdgpu_kernel void @moe_fwht_swiglu_fwht_q8_w32(
    ptr addrspace(1) noalias readonly %gate_rot,  ; [B*8, 512] F32 (m128=0) or BF16 (m128=1)
    ptr addrspace(1) noalias readonly %up_rot,    ; [B*8, 512] F32 (m128=0) or BF16 (m128=1)
    ptr addrspace(1) noalias readonly %sv_gate,   ; [512] FP16
    ptr addrspace(1) noalias readonly %sv_up,     ; [512] FP16
    ptr addrspace(1) noalias readonly %su_down,   ; [512] FP16
    ptr addrspace(1) noalias writeonly %out_i8,   ; [B*8, 512] int8
    ptr addrspace(1) noalias writeonly %out_sc,   ; per-32 (m128=0) or per-128 (m128=1)
    i32 %m128) #1 {
entry:
  %lane    = call i32 @llvm.amdgcn.workitem.id.x() ; 0..31
  %blk     = call i32 @llvm.amdgcn.workgroup.id.x(); 0..(B*8*4 - 1)
  %blk64   = zext i32 %blk to i64
  %local_b = and i32 %blk, 3
  %g_off64 = shl nuw i64 %blk64, 7
  %s_off   = shl nuw i32 %local_b, 7
  %l4      = shl nuw i32 %lane, 2
  %l4_64   = zext i32 %l4 to i64
  %s_idx   = add nuw i32 %s_off, %l4
  %g64     = add nuw i64 %g_off64, %l4_64
  %s64     = zext i32 %s_idx to i64
  %is128   = icmp ne i32 %m128, 0
  br i1 %is128, label %ld_bf16, label %ld_f32

ld_bf16:
  %pgr = getelementptr inbounds i16, ptr addrspace(1) %gate_rot, i64 %g64
  %pur = getelementptr inbounds i16, ptr addrspace(1) %up_rot,   i64 %g64
  %grb = load <4 x i16>, ptr addrspace(1) %pgr, align 8
  %urb = load <4 x i16>, ptr addrspace(1) %pur, align 8
  %vgb = call <4 x float> @bf16x4_to_f32x4(<4 x i16> %grb)
  %vub = call <4 x float> @bf16x4_to_f32x4(<4 x i16> %urb)
  br label %do_fw

ld_f32:
  %pg  = getelementptr inbounds float, ptr addrspace(1) %gate_rot, i64 %g64
  %pu  = getelementptr inbounds float, ptr addrspace(1) %up_rot,   i64 %g64
  %vgf = load <4 x float>, ptr addrspace(1) %pg, align 16
  %vuf = load <4 x float>, ptr addrspace(1) %pu, align 16
  br label %do_fw

do_fw:
  %vg = phi <4 x float> [ %vgb, %ld_bf16 ], [ %vgf, %ld_f32 ]
  %vu = phi <4 x float> [ %vub, %ld_bf16 ], [ %vuf, %ld_f32 ]

  %psg = getelementptr inbounds half, ptr addrspace(1) %sv_gate, i64 %s64
  %psu = getelementptr inbounds half, ptr addrspace(1) %sv_up,   i64 %s64
  %psd = getelementptr inbounds half, ptr addrspace(1) %su_down, i64 %s64
  %hg4 = load <4 x half>, ptr addrspace(1) %psg, align 8
  %hu4 = load <4 x half>, ptr addrspace(1) %psu, align 8
  %hd4 = load <4 x half>, ptr addrspace(1) %psd, align 8
  %fg4 = fpext <4 x half> %hg4 to <4 x float>
  %fu4 = fpext <4 x half> %hu4 to <4 x float>
  %fd4 = fpext <4 x half> %hd4 to <4 x float>

  %wg = call fastcc <4 x float> @fwht128_vec4(<4 x float> %vg, i32 %lane)
  %wu = call fastcc <4 x float> @fwht128_vec4(<4 x float> %vu, i32 %lane)
  %g4 = fmul <4 x float> %wg, %fg4
  %u4 = fmul <4 x float> %wu, %fu4

  %ge0 = extractelement <4 x float> %g4, i32 0
  %ge1 = extractelement <4 x float> %g4, i32 1
  %ge2 = extractelement <4 x float> %g4, i32 2
  %ge3 = extractelement <4 x float> %g4, i32 3
  %sg0 = call float @silu_f32(float %ge0)
  %sg1 = call float @silu_f32(float %ge1)
  %sg2 = call float @silu_f32(float %ge2)
  %sg3 = call float @silu_f32(float %ge3)
  %sv0 = insertelement <4 x float> undef, float %sg0, i32 0
  %sv1 = insertelement <4 x float> %sv0,  float %sg1, i32 1
  %sv2 = insertelement <4 x float> %sv1,  float %sg2, i32 2
  %sv3 = insertelement <4 x float> %sv2,  float %sg3, i32 3
  %m4  = fmul <4 x float> %sv3, %u4
  %mp  = fmul <4 x float> %m4,  %fd4
  %out = call fastcc <4 x float> @fwht128_vec4(<4 x float> %mp, i32 %lane)

  %x0  = extractelement <4 x float> %out, i32 0
  %x1  = extractelement <4 x float> %out, i32 1
  %x2  = extractelement <4 x float> %out, i32 2
  %x3  = extractelement <4 x float> %out, i32 3
  %a0  = call float @llvm.fabs.f32(float %x0)
  %a1  = call float @llvm.fabs.f32(float %x1)
  %a2  = call float @llvm.fabs.f32(float %x2)
  %a3  = call float @llvm.fabs.f32(float %x3)
  %m01 = call float @llvm.maxnum.f32(float %a0, float %a1)
  %m23 = call float @llvm.maxnum.f32(float %a2, float %a3)
  %mlc = call float @llvm.maxnum.f32(float %m01, float %m23)
  %am8 = call fastcc float @w8_max(float %mlc)
  %am32 = call float @w32_max(float %am8)
  %amx = select i1 %is128, float %am32, float %am8
  %sc  = fmul float %amx, 0x3F80204080000000
  %gt0 = fcmp ogt float %amx, 0.0
  %rcp = call float @llvm.amdgcn.rcp.f32(float %amx)
  %isc = fmul float 127.0, %rcp
  %inv = select i1 %gt0, float %isc, float 0.0

  %q0f = fmul float %x0, %inv
  %q1f = fmul float %x1, %inv
  %q2f = fmul float %x2, %inv
  %q3f = fmul float %x3, %inv
  %r0f = call float @llvm.rint.f32(float %q0f)
  %r1f = call float @llvm.rint.f32(float %q1f)
  %r2f = call float @llvm.rint.f32(float %q2f)
  %r3f = call float @llvm.rint.f32(float %q3f)
  %c0a = call float @llvm.minnum.f32(float %r0f, float 127.0)
  %c0b = call float @llvm.maxnum.f32(float %c0a, float -127.0)
  %c1a = call float @llvm.minnum.f32(float %r1f, float 127.0)
  %c1b = call float @llvm.maxnum.f32(float %c1a, float -127.0)
  %c2a = call float @llvm.minnum.f32(float %r2f, float 127.0)
  %c2b = call float @llvm.maxnum.f32(float %c2a, float -127.0)
  %c3a = call float @llvm.minnum.f32(float %r3f, float 127.0)
  %c3b = call float @llvm.maxnum.f32(float %c3a, float -127.0)
  %i0  = fptosi float %c0b to i8
  %i1  = fptosi float %c1b to i8
  %i2  = fptosi float %c2b to i8
  %i3  = fptosi float %c3b to i8
  %iv0 = insertelement <4 x i8> undef, i8 %i0, i32 0
  %iv1 = insertelement <4 x i8> %iv0,  i8 %i1, i32 1
  %iv2 = insertelement <4 x i8> %iv1,  i8 %i2, i32 2
  %iv3 = insertelement <4 x i8> %iv2,  i8 %i3, i32 3
  %pio = getelementptr inbounds i8, ptr addrspace(1) %out_i8, i64 %g64
  store <4 x i8> %iv3, ptr addrspace(1) %pio, align 4

  %sub_l = and i32 %lane, 7
  %is_l0 = icmp eq i32 %lane, 0
  %is_s0 = icmp eq i32 %sub_l, 0
  %do_sc = select i1 %is128, i1 %is_l0, i1 %is_s0
  br i1 %do_sc, label %wr_sc, label %done

wr_sc:
  %qb64_32 = lshr i64 %g64, 5
  %qb64 = select i1 %is128, i64 %blk64, i64 %qb64_32
  %pso  = getelementptr inbounds float, ptr addrspace(1) %out_sc, i64 %qb64
  store float %sc, ptr addrspace(1) %pso, align 4
  br label %done

done:
  ret void
}

; ---------- 53. Fused Linear-FWHT MoE Reduce + Shared Expert (F32 or BF16 exps_rot) ----------
; Grid: (B * 16) * 32, WG = 32 (16 blocks of 128 = 2048 per token!)
define amdgpu_kernel void @moe_reduce_fwht_shexp_w32(
    ptr addrspace(1) noalias readonly %exps_rot_all, ; [B, 8, 2048] F32 (is_bf16=0) or BF16 (is_bf16=1)
    ptr addrspace(1) noalias readonly %exp_w8_all,   ; [B, 8]
    ptr addrspace(1) noalias readonly %sv_down,      ; [2048] FP16
    ptr addrspace(1) noalias readonly %shexp_out_all,; [B, 2048]
    ptr addrspace(1) noalias readonly %sh_gate1_all, ; [B]
    ptr addrspace(1) noalias writeonly %ffn_out_all,
    i32 %is_bf16) #1 {
entry:
  %lane  = call i32 @llvm.amdgcn.workitem.id.x() ; 0..31
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x(); 0..(B*16 - 1)
  %b     = lshr i32 %gid, 4                      ; token idx
  %blk   = and i32 %gid, 15                      ; 0..15 (128-elem block in 2048)
  %b64   = zext i32 %b to i64
  %b16k  = shl i64 %b64, 14                      ; b * 8 * 2048
  %b8    = shl i64 %b64, 3                       ; b * 8
  %b2k   = shl i64 %b64, 11                      ; b * 2048
  %blk128 = shl i32 %blk, 7
  %l4    = shl i32 %lane, 2
  %i     = add i32 %blk128, %l4                  ; 0..2044
  %i64   = zext i32 %i to i64
  %bf16_m = icmp ne i32 %is_bf16, 0

  %exps_f = getelementptr inbounds float, ptr addrspace(1) %exps_rot_all, i64 %b16k
  %exps_h = getelementptr inbounds i16,   ptr addrspace(1) %exps_rot_all, i64 %b16k
  %ew_b   = getelementptr inbounds float, ptr addrspace(1) %exp_w8_all,   i64 %b8
  br label %eloop

eloop:
  %e   = phi i32 [ 0, %entry ], [ %en, %ejoin ]
  %acc = phi <4 x float> [ zeroinitializer, %entry ], [ %acc_n, %ejoin ]
  %ce  = icmp ult i32 %e, 8
  br i1 %ce, label %ebody, label %do_fwht

ebody:
  %e64  = zext i32 %e to i64
  %pw   = getelementptr inbounds float, ptr addrspace(1) %ew_b, i64 %e64
  %we   = load float, ptr addrspace(1) %pw, align 4
  %wv0  = insertelement <4 x float> undef, float %we, i32 0
  %wv   = shufflevector <4 x float> %wv0, <4 x float> undef, <4 x i32> zeroinitializer
  %e2k  = shl i64 %e64, 11
  %off  = add i64 %e2k, %i64
  br i1 %bf16_m, label %e_bf, label %e_f32
e_bf:
  %peb  = getelementptr inbounds i16, ptr addrspace(1) %exps_h, i64 %off
  %vb   = load <4 x i16>, ptr addrspace(1) %peb, align 8
  %veb  = call <4 x float> @bf16x4_to_f32x4(<4 x i16> %vb)
  br label %ejoin
e_f32:
  %pef  = getelementptr inbounds float, ptr addrspace(1) %exps_f, i64 %off
  %vef  = load <4 x float>, ptr addrspace(1) %pef, align 16
  br label %ejoin
ejoin:
  %ve   = phi <4 x float> [ %veb, %e_bf ], [ %vef, %e_f32 ]
  %prd  = fmul <4 x float> %ve, %wv
  %acc_n = fadd <4 x float> %acc, %prd
  %en   = add i32 %e, 1
  br label %eloop

do_fwht:
  %fw   = call fastcc <4 x float> @fwht128_vec4(<4 x float> %acc, i32 %lane)
  %psv  = getelementptr inbounds half, ptr addrspace(1) %sv_down, i64 %i64
  %svh  = load <4 x half>, ptr addrspace(1) %psv, align 8
  %svf  = fpext <4 x half> %svh to <4 x float>
  %rot  = fmul <4 x float> %fw, %svf

  %pshg = getelementptr inbounds float, ptr addrspace(1) %sh_gate1_all, i64 %b64
  %sh_r = load float, ptr addrspace(1) %pshg, align 4
  %sh_g = call float @sigmoid_f32(float %sh_r)
  %sg0  = insertelement <4 x float> undef, float %sh_g, i32 0
  %sgv  = shufflevector <4 x float> %sg0, <4 x float> undef, <4 x i32> zeroinitializer
  %sh_o = add i64 %b2k, %i64
  %psh  = getelementptr inbounds float, ptr addrspace(1) %shexp_out_all, i64 %sh_o
  %vsh  = load <4 x float>, ptr addrspace(1) %psh, align 16
  %sh_p = fmul <4 x float> %vsh, %sgv
  %tot  = fadd <4 x float> %rot, %sh_p

  %po   = getelementptr inbounds float, ptr addrspace(1) %ffn_out_all, i64 %sh_o
  store <4 x float> %tot, ptr addrspace(1) %po, align 16
  ret void
}

; ---------- 54. Fused HC Combine + Next-Subblock HC RMSNorm (B=1..31, eliminates 78 launches + res_hc reload!) ----------
; Grid: (B * 4) * 128, WG = 128 (uses 8 KiB @lds_hc_x so updated res_hc is normalized straight from LDS!)
; (hc_combine_norm_w32 merged into unified kernel)

; ---------- 55. Fused HC Combine + Next-Subblock HC RMSNorm + Per-32 Q8 Quantize (B>=32, -5.0 GB/chunk!) ----------
define amdgpu_kernel void @hc_combine_norm_q8_w32(
    ptr addrspace(1) %res_hc_all,                ; [B, 4, 2048]
    ptr addrspace(1) noalias readonly %cur_all,  ; [B, 2048]
    ptr addrspace(1) noalias readonly %lo_inj_all,; [B, down_N]
    ptr addrspace(1) noalias readonly %w_norm,   ; [4, 2048]
    ptr addrspace(1) noalias writeonly %out_xn_all,; [B, 4, 2048]
    ptr addrspace(1) noalias writeonly %out_i8_all,; [B, 8192]
    ptr addrspace(1) noalias writeonly %out_sc_all,; [B, 256]
    i32 %down_N,
    float %eps) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x() ; 0..127
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x(); 0..(B*4-1)
  %b    = lshr i32 %gid, 2
  %s    = and i32 %gid, 3
  %b64  = zext i32 %b to i64
  %s64  = zext i32 %s to i64
  %b8k  = shl i64 %b64, 13
  %b2k  = shl i64 %b64, 11
  %b256 = shl i64 %b64, 8
  %dn64 = zext i32 %down_N to i64
  %io0  = mul i64 %b64, %dn64
  %io1  = add i64 %io0, 256
  %ioff = add i64 %io1, %s64
  %pinj = getelementptr inbounds float, ptr addrspace(1) %lo_inj_all, i64 %ioff
  %inj  = load float, ptr addrspace(1) %pinj, align 4
  %sg   = call float @sigmoid_f32(float %inj)
  %w_sc = fmul float %sg, 2.0
  %wv0  = insertelement <4 x float> undef, float %w_sc, i32 0
  %wv   = shufflevector <4 x float> %wv0, <4 x float> undef, <4 x i32> zeroinitializer

  %res_hc = getelementptr inbounds float, ptr addrspace(1) %res_hc_all, i64 %b8k
  %cur    = getelementptr inbounds float, ptr addrspace(1) %cur_all,    i64 %b2k
  %out_xn = getelementptr inbounds half,  ptr addrspace(1) %out_xn_all, i64 %b8k
  %out_i8 = getelementptr inbounds i8,    ptr addrspace(1) %out_i8_all, i64 %b8k
  %out_sc = getelementptr inbounds float, ptr addrspace(1) %out_sc_all, i64 %b256
  %wave   = lshr i32 %tid, 5
  %lane   = and i32 %tid, 31
  %base   = shl i32 %s, 11
  %t4     = shl i32 %tid, 2
  br label %sum_loop

sum_loop:
  %i  = phi i32 [ %t4, %entry ], [ %i_next, %sum_body ]
  %ss = phi float [ 0.0, %entry ], [ %ss_next, %sum_body ]
  %c  = icmp ult i32 %i, 2048
  br i1 %c, label %sum_body, label %reduce

sum_body:
  %idx = add i32 %base, %i
  %i64 = zext i32 %idx to i64
  %c64 = zext i32 %i to i64
  %px  = getelementptr inbounds float, ptr addrspace(1) %res_hc, i64 %i64
  %pc  = getelementptr inbounds float, ptr addrspace(1) %cur,    i64 %c64
  %vr  = load <4 x float>, ptr addrspace(1) %px, align 16
  %vc  = load <4 x float>, ptr addrspace(1) %pc, align 16
  %vp  = fmul <4 x float> %vc, %wv
  %v4  = fadd <4 x float> %vr, %vp
  store <4 x float> %v4, ptr addrspace(1) %px, align 16
  %plx = getelementptr inbounds [2048 x float], ptr addrspace(3) @lds_hc_x, i32 0, i32 %i
  store <4 x float> %v4, ptr addrspace(3) %plx, align 16
  %v2  = fmul <4 x float> %v4, %v4
  %e0  = extractelement <4 x float> %v2, i32 0
  %e1  = extractelement <4 x float> %v2, i32 1
  %e2  = extractelement <4 x float> %v2, i32 2
  %e3  = extractelement <4 x float> %v2, i32 3
  %s01 = fadd float %e0, %e1
  %s23 = fadd float %e2, %e3
  %sl  = fadd float %s01, %s23
  %ss_next = fadd float %ss, %sl
  %i_next  = add i32 %i, 512
  br label %sum_loop

reduce:
  %wsum  = call float @w32_sum(float %ss)
  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %wr_lds, label %sync_lds

wr_lds:
  %pl = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 %wave
  store float %wsum, ptr addrspace(3) %pl, align 4
  br label %sync_lds

sync_lds:
  call void @wg_barrier()
  %p0l = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 0
  %p1l = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 1
  %p2l = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 2
  %p3l = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_wide, i32 0, i32 3
  %v0l = load float, ptr addrspace(3) %p0l, align 4
  %v1l = load float, ptr addrspace(3) %p1l, align 4
  %v2l = load float, ptr addrspace(3) %p2l, align 4
  %v3l = load float, ptr addrspace(3) %p3l, align 4
  %sa  = fadd float %v0l, %v1l
  %sb  = fadd float %v2l, %v3l
  %tot = fadd float %sa, %sb
  %mn  = fmul float %tot, 0x3F40000000000000
  %me  = fadd float %mn, %eps
  %sq  = call float @llvm.sqrt.f32(float %me)
  %inv = call float @llvm.amdgcn.rcp.f32(float %sq)

  %s64_blk = shl i32 %s, 6
  %w16_blk = shl i32 %wave, 4
  %blk0    = add i32 %s64_blk, %w16_blk
  br label %qloop

qloop:
  %j  = phi i32 [ 0, %sync_lds ], [ %j_n, %qnext ]
  %cq = icmp ult i32 %j, 16
  br i1 %cq, label %qbody, label %exit

qbody:
  %blk   = add i32 %blk0, %j
  %el    = shl i32 %blk, 5
  %el_i  = add i32 %el, %lane
  %el64  = zext i32 %el_i to i64
  %loc_i = and i32 %el_i, 2047

  %plxi  = getelementptr inbounds [2048 x float], ptr addrspace(3) @lds_hc_x, i32 0, i32 %loc_i
  %pwi   = getelementptr inbounds float, ptr addrspace(1) %w_norm, i64 %el64
  %pxo   = getelementptr inbounds half,  ptr addrspace(1) %out_xn, i64 %el64
  %pio   = getelementptr inbounds i8,    ptr addrspace(1) %out_i8, i64 %el64

  %xv    = load float, ptr addrspace(3) %plxi, align 4
  %wv_n  = load float, ptr addrspace(1) %pwi, align 4
  %nx    = fmul float %xv, %inv
  %yv    = fmul float %nx, %wv_n
  %has_xn = icmp ne ptr addrspace(1) %out_xn_all, null
  br i1 %has_xn, label %st_xn, label %chk_q8
st_xn:
  %xn_f32 = icmp eq ptr addrspace(1) %out_i8_all, null
  br i1 %xn_f32, label %st_xnf, label %st_xnh
st_xnf:
  %out_xnf = getelementptr inbounds float, ptr addrspace(1) %out_xn_all, i64 %b8k
  %pxof  = getelementptr inbounds float, ptr addrspace(1) %out_xnf, i64 %el64
  store float %yv, ptr addrspace(1) %pxof, align 4
  br label %chk_q8
st_xnh:
  %yvh   = fptrunc float %yv to half
  store half %yvh, ptr addrspace(1) %pxo, align 2
  br label %chk_q8
chk_q8:
  %skip_q8 = icmp eq ptr addrspace(1) %out_sc_all, null
  br i1 %skip_q8, label %qnext, label %do_q8
do_q8:

  %av    = call float @llvm.fabs.f32(float %yv)
  %amx   = call float @w32_max(float %av)
  %sc    = fdiv float %amx, 127.0
  %gt0   = fcmp ogt float %amx, 0.0
  %isc   = fdiv float 127.0, %amx
  %iscl  = select i1 %gt0, float %isc, float 0.0
  %qf0   = fmul float %yv, %iscl
  %qfr   = call float @llvm.rint.f32(float %qf0)
  %qcl1  = call float @llvm.minnum.f32(float %qfr, float 127.0)
  %qcl2  = call float @llvm.maxnum.f32(float %qcl1, float -127.0)
  %qi32  = fptosi float %qcl2 to i32
  %qi8   = trunc i32 %qi32 to i8
  store i8 %qi8, ptr addrspace(1) %pio, align 1
  br i1 %is_l0, label %wr_sc, label %qnext

wr_sc:
  %blk64 = zext i32 %blk to i64
  %pso   = getelementptr inbounds float, ptr addrspace(1) %out_sc, i64 %blk64
  store float %sc, ptr addrspace(1) %pso, align 4
  br label %qnext

qnext:
  %j_n = add i32 %j, 1
  br label %qloop

exit:
  ret void
}

; ============================================================================
; Stage 9B: Native RDNA 3.5 v_dot4_i32_iu8 (sudot4) Fused HC & MoE B=2..8 Kernels
; ============================================================================

define internal i32 @sdot4_chain4(<4 x i32> %w, <4 x i32> %x) alwaysinline {
  %w0 = extractelement <4 x i32> %w, i32 0
  %w1 = extractelement <4 x i32> %w, i32 1
  %w2 = extractelement <4 x i32> %w, i32 2
  %w3 = extractelement <4 x i32> %w, i32 3
  %x0 = extractelement <4 x i32> %x, i32 0
  %x1 = extractelement <4 x i32> %x, i32 1
  %x2 = extractelement <4 x i32> %x, i32 2
  %x3 = extractelement <4 x i32> %x, i32 3
  %d0 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w0, i1 true, i32 %x0, i32 0, i1 false)
  %d1 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w1, i1 true, i32 %x1, i32 %d0, i1 false)
  %d2 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w2, i1 true, i32 %x2, i32 %d1, i1 false)
  %d3 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w3, i1 true, i32 %x3, i32 %d2, i1 false)
  ret i32 %d3
}

define internal i32 @i4_lo_to_i8_1(i32 %raw) alwaysinline {
  %u = and i32 %raw, 252645135
  %a = add i32 %u, 2021161080
  %s = xor i32 %a, -2139062144
  ret i32 %s
}

define internal i32 @i4_hi_to_i8_1(i32 %raw) alwaysinline {
  %r = lshr i32 %raw, 4
  %u = and i32 %r, 252645135
  %a = add i32 %u, 2021161080
  %s = xor i32 %a, -2139062144
  ret i32 %s
}

; Stage 9B-2c: Fused HC Up + Sigmoid + 4-Stream Mean using v_dot4_i32_iu8 (B=2..8)
; Uses lo_i8[B, 256] + lo_sc[B, 8] produced for free by hc_lo_q8_batch_w32!
; Grid: (2048/4)*128, WG: 128
define amdgpu_kernel void @gemm_q8_0_hc_up_mix_sdot4_batch_w32(
    ptr addrspace(1) noalias readonly %w_up_q8,
    ptr addrspace(1) noalias readonly %lo_i8,
    ptr addrspace(1) noalias readonly %lo_sc,
    ptr addrspace(1) noalias readonly %xn_batch,
    ptr addrspace(1) noalias writeonly %mixed_batch,
    i32 %B) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %g4   = shl i32 %gid, 2
  %i    = add i32 %g4, %wave
  %ok   = icmp ult i32 %i, 2048
  br i1 %ok, label %work, label %exit

work:
  %i64    = zext i32 %i to i64
  %blk    = lshr i32 %lane, 2
  %sub    = and i32 %lane, 3
  %blk64  = zext i32 %blk to i64
  %boff   = mul i64 %blk64, 34
  %qoff0  = shl i32 %sub, 3
  %qoff   = add i32 %qoff0, 2
  %qoff64 = zext i32 %qoff to i64
  %l8     = shl i32 %lane, 3
  %l8_64  = zext i32 %l8 to i64

  %r0_off = mul i64 %i64, 272
  %rw0    = getelementptr inbounds i8, ptr addrspace(1) %w_up_q8, i64 %r0_off
  %rw1    = getelementptr inbounds i8, ptr addrspace(1) %rw0, i64 557056
  %rw2    = getelementptr inbounds i8, ptr addrspace(1) %rw1, i64 557056
  %rw3    = getelementptr inbounds i8, ptr addrspace(1) %rw2, i64 557056

  %pb0  = getelementptr inbounds i8, ptr addrspace(1) %rw0, i64 %boff
  %dh0  = load half, ptr addrspace(1) %pb0, align 2
  %df0  = fpext half %dh0 to float
  %pq0a = getelementptr inbounds i8, ptr addrspace(1) %pb0, i64 %qoff64
  %pq0b = getelementptr inbounds i8, ptr addrspace(1) %pq0a, i64 4
  %w0a  = load i32, ptr addrspace(1) %pq0a, align 2
  %w0b  = load i32, ptr addrspace(1) %pq0b, align 2

  %pb1  = getelementptr inbounds i8, ptr addrspace(1) %rw1, i64 %boff
  %dh1  = load half, ptr addrspace(1) %pb1, align 2
  %df1  = fpext half %dh1 to float
  %pq1a = getelementptr inbounds i8, ptr addrspace(1) %pb1, i64 %qoff64
  %pq1b = getelementptr inbounds i8, ptr addrspace(1) %pq1a, i64 4
  %w1a  = load i32, ptr addrspace(1) %pq1a, align 2
  %w1b  = load i32, ptr addrspace(1) %pq1b, align 2

  %pb2  = getelementptr inbounds i8, ptr addrspace(1) %rw2, i64 %boff
  %dh2  = load half, ptr addrspace(1) %pb2, align 2
  %df2  = fpext half %dh2 to float
  %pq2a = getelementptr inbounds i8, ptr addrspace(1) %pb2, i64 %qoff64
  %pq2b = getelementptr inbounds i8, ptr addrspace(1) %pq2a, i64 4
  %w2a  = load i32, ptr addrspace(1) %pq2a, align 2
  %w2b  = load i32, ptr addrspace(1) %pq2b, align 2

  %pb3  = getelementptr inbounds i8, ptr addrspace(1) %rw3, i64 %boff
  %dh3  = load half, ptr addrspace(1) %pb3, align 2
  %df3  = fpext half %dh3 to float
  %pq3a = getelementptr inbounds i8, ptr addrspace(1) %pb3, i64 %qoff64
  %pq3b = getelementptr inbounds i8, ptr addrspace(1) %pq3a, i64 4
  %w3a  = load i32, ptr addrspace(1) %pq3a, align 2
  %w3b  = load i32, ptr addrspace(1) %pq3b, align 2

  %is0 = icmp eq i32 %lane, 0
  br label %bloop

bloop:
  %b  = phi i32 [ 0, %work ], [ %bn, %bnext ]
  %cb = icmp ult i32 %b, %B
  br i1 %cb, label %bbody, label %exit

bbody:
  %b64   = zext i32 %b to i64
  %xo0   = shl i64 %b64, 8 ; b * 256
  %xo    = add i64 %xo0, %l8_64
  %pxa   = getelementptr inbounds i8, ptr addrspace(1) %lo_i8, i64 %xo
  %pxb   = getelementptr inbounds i8, ptr addrspace(1) %pxa, i64 4
  %xa    = load i32, ptr addrspace(1) %pxa, align 4
  %xb    = load i32, ptr addrspace(1) %pxb, align 4
  %so0   = shl i64 %b64, 3 ; b * 8
  %so    = add i64 %so0, %blk64
  %ps    = getelementptr inbounds float, ptr addrspace(1) %lo_sc, i64 %so
  %xs    = load float, ptr addrspace(1) %ps, align 4

  %d0a = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w0a, i1 true, i32 %xa, i32 0, i1 false)
  %d0b = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w0b, i1 true, i32 %xb, i32 %d0a, i1 false)
  %d1a = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w1a, i1 true, i32 %xa, i32 0, i1 false)
  %d1b = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w1b, i1 true, i32 %xb, i32 %d1a, i1 false)
  %d2a = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w2a, i1 true, i32 %xa, i32 0, i1 false)
  %d2b = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w2b, i1 true, i32 %xb, i32 %d2a, i1 false)
  %d3a = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w3a, i1 true, i32 %xa, i32 0, i1 false)
  %d3b = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w3b, i1 true, i32 %xb, i32 %d3a, i1 false)

  %f0i = sitofp i32 %d0b to float
  %f1i = sitofp i32 %d1b to float
  %f2i = sitofp i32 %d2b to float
  %f3i = sitofp i32 %d3b to float
  %s0p = fmul float %df0, %xs
  %s1p = fmul float %df1, %xs
  %s2p = fmul float %df2, %xs
  %s3p = fmul float %df3, %xs
  %v0  = fmul float %s0p, %f0i
  %v1  = fmul float %s1p, %f1i
  %v2  = fmul float %s2p, %f2i
  %v3  = fmul float %s3p, %f3i

  %g0  = call float @w32_sum(float %v0)
  %g1  = call float @w32_sum(float %v1)
  %g2  = call float @w32_sum(float %v2)
  %g3  = call float @w32_sum(float %v3)
  br i1 %is0, label %st, label %bnext

st:
  %xn_o = shl i64 %b64, 13
  %xn_i = add i64 %xn_o, %i64
  %pxn0 = getelementptr inbounds half, ptr addrspace(1) %xn_batch, i64 %xn_i
  %pxn1 = getelementptr inbounds half, ptr addrspace(1) %pxn0, i64 2048
  %pxn2 = getelementptr inbounds half, ptr addrspace(1) %pxn1, i64 2048
  %pxn3 = getelementptr inbounds half, ptr addrspace(1) %pxn2, i64 2048
  %xh0  = load half, ptr addrspace(1) %pxn0, align 2
  %xh1  = load half, ptr addrspace(1) %pxn1, align 2
  %xh2  = load half, ptr addrspace(1) %pxn2, align 2
  %xh3  = load half, ptr addrspace(1) %pxn3, align 2
  %xv0  = fpext half %xh0 to float
  %xv1  = fpext half %xh1 to float
  %xv2  = fpext half %xh2 to float
  %xv3  = fpext half %xh3 to float
  %sg0  = call float @sigmoid_f32(float %g0)
  %sg1  = call float @sigmoid_f32(float %g1)
  %sg2  = call float @sigmoid_f32(float %g2)
  %sg3  = call float @sigmoid_f32(float %g3)
  %ma0  = fmul float %xv0, %sg0
  %ma1  = call float @llvm.fma.f32(float %xv1, float %sg1, float %ma0)
  %ma2  = call float @llvm.fma.f32(float %xv2, float %sg2, float %ma1)
  %ma3  = call float @llvm.fma.f32(float %xv3, float %sg3, float %ma2)
  %mres = fmul float %ma3, 0.25
  %mo   = shl i64 %b64, 11
  %mi   = add i64 %mo, %i64
  %pm   = getelementptr inbounds float, ptr addrspace(1) %mixed_batch, i64 %mi
  store float %mres, ptr addrspace(1) %pm, align 4
  br label %bnext

bnext:
  %bn = add i32 %b, 1
  br label %bloop

exit:
  ret void
}

; Stage 9B-3a: Fused MoE Gate+Up I4R128 Grouped Batch (B=2..8) using v_dot4_i32_iu8!
; 4x less L1 x traffic + zero sitofp on weights + 4x chained sudot4 per 16-elem chunk!
; Grid: ((max_u*512+3)/4)*128, WG: 128
define amdgpu_kernel void @gemm_jko_i4r128_exps_sdot4_gate_up_w32(
    ptr addrspace(1) noalias readonly %wg_nibbles,
    ptr addrspace(1) noalias readonly %wg_scales,
    ptr addrspace(1) noalias readonly %wu_nibbles,
    ptr addrspace(1) noalias readonly %wu_scales,
    ptr addrspace(1) noalias readonly %uniq_eids,
    ptr addrspace(1) noalias readonly %tok_masks,
    ptr addrspace(1) noalias readonly %slot_map,
    ptr addrspace(1) noalias readonly %n_uniq_ptr,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias writeonly %yg_batch,
    ptr addrspace(1) noalias writeonly %yu_batch) #5 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %g0    = shl i32 %gid, 2
  %idx   = add i32 %g0, %wave
  %n_u   = load i32, ptr addrspace(1) %n_uniq_ptr, align 4
  %totN  = shl i32 %n_u, 9 ; n_u * 512
  %ok    = icmp ult i32 %idx, %totN
  br i1 %ok, label %setup, label %exit

setup:
  %u      = lshr i32 %idx, 9
  %r      = and i32 %idx, 511
  %u64    = zext i32 %u to i64
  %peid   = getelementptr inbounds i32, ptr addrspace(1) %uniq_eids, i64 %u64
  %pmsk   = getelementptr inbounds i32, ptr addrspace(1) %tok_masks, i64 %u64
  %eid    = load i32, ptr addrspace(1) %peid, align 4
  %mask0  = load i32, ptr addrspace(1) %pmsk, align 4

  %eid64  = zext i32 %eid to i64
  %r64    = zext i32 %r to i64
  %er     = shl i64 %eid64, 9 ; eid * 512
  %row_g  = add i64 %er, %r64
  %blk_g  = shl i64 %row_g, 4 ; * 16 blocks (K=2048)
  %nib_g  = shl i64 %blk_g, 6 ; * 64 bytes/block

  %sb8     = lshr i32 %lane, 2 ; 0..7
  %ch8     = and i32 %lane, 3  ; 0..3 -> 16 elems at 16*ch8 (all inside one 32-elem x_sc block!)
  %co8     = shl i32 %ch8, 4
  %lb16    = shl i32 %lane, 4
  %lb16_64 = zext i32 %lb16 to i64
  %sb8_64  = zext i32 %sb8 to i64
  %b1_64   = add i64 %sb8_64, 8
  %qo_t1   = add i64 %lb16_64, 512

  ; Load Gate & Up I4R128 weights ONCE outside mloop
  %wgn_row = getelementptr inbounds i8, ptr addrspace(1) %wg_nibbles, i64 %nib_g
  %wgs_row = getelementptr inbounds half, ptr addrspace(1) %wg_scales, i64 %blk_g
  %pg_t0   = getelementptr inbounds i8, ptr addrspace(1) %wgn_row, i64 %lb16_64
  %rg_t0   = load <4 x i32>, ptr addrspace(1) %pg_t0, align 16
  %pgs_t0  = getelementptr inbounds half, ptr addrspace(1) %wgs_row, i64 %sb8_64
  %dg_t0h  = load half, ptr addrspace(1) %pgs_t0, align 2
  %dg_t0   = fpext half %dg_t0h to float
  %pg_t1   = getelementptr inbounds i8, ptr addrspace(1) %wgn_row, i64 %qo_t1
  %rg_t1   = load <4 x i32>, ptr addrspace(1) %pg_t1, align 16
  %pgs_t1  = getelementptr inbounds half, ptr addrspace(1) %wgs_row, i64 %b1_64
  %dg_t1h  = load half, ptr addrspace(1) %pgs_t1, align 2
  %dg_t1   = fpext half %dg_t1h to float

  %wun_row = getelementptr inbounds i8, ptr addrspace(1) %wu_nibbles, i64 %nib_g
  %wus_row = getelementptr inbounds half, ptr addrspace(1) %wu_scales, i64 %blk_g
  %pu_t0   = getelementptr inbounds i8, ptr addrspace(1) %wun_row, i64 %lb16_64
  %ru_t0   = load <4 x i32>, ptr addrspace(1) %pu_t0, align 16
  %pus_t0  = getelementptr inbounds half, ptr addrspace(1) %wus_row, i64 %sb8_64
  %du_t0h  = load half, ptr addrspace(1) %pus_t0, align 2
  %du_t0   = fpext half %du_t0h to float
  %pu_t1   = getelementptr inbounds i8, ptr addrspace(1) %wun_row, i64 %qo_t1
  %ru_t1   = load <4 x i32>, ptr addrspace(1) %pu_t1, align 16
  %pus_t1  = getelementptr inbounds half, ptr addrspace(1) %wus_row, i64 %b1_64
  %du_t1h  = load half, ptr addrspace(1) %pus_t1, align 2
  %du_t1   = fpext half %du_t1h to float

  %kb_0   = shl i32 %sb8, 7
  %kl_0   = add i32 %kb_0, %co8
  %kh_0   = add i32 %kl_0, 64
  %kl0_64 = zext i32 %kl_0 to i64
  %kh0_64 = zext i32 %kh_0 to i64
  %kl1_64 = add i64 %kl0_64, 1024
  %kh1_64 = add i64 %kh0_64, 1024

  %sb4    = shl i32 %sb8, 2
  %ch_hi  = lshr i32 %ch8, 1 ; 0 for 0..31, 1 for 32..63
  %qbl0   = add i32 %sb4, %ch_hi
  %qbl0_64 = zext i32 %qbl0 to i64
  %qbh0_64 = add i64 %qbl0_64, 2
  %qbl1_64 = add i64 %qbl0_64, 32
  %qbh1_64 = add i64 %qbh0_64, 32
  %u8     = shl i64 %u64, 5
  %is0    = icmp eq i32 %lane, 0
  br label %mloop

mloop:
  %m8  = phi i32 [ %mask0, %setup ], [ %m8_next, %mnext ]
  %cm8 = icmp ne i32 %m8, 0
  br i1 %cm8, label %mbody, label %exit

mbody:
  %b8     = call i32 @llvm.cttz.i32(i32 %m8, i1 true)
  %b8_64  = zext i32 %b8 to i64
  %sm8_i  = add i64 %u8, %b8_64
  %psm8   = getelementptr inbounds i32, ptr addrspace(1) %slot_map, i64 %sm8_i
  %sl8    = load i32, ptr addrspace(1) %psm8, align 4
  %sl8_64 = zext i32 %sl8 to i64
  %xo8    = shl i64 %b8_64, 11 ; b8 * 2048
  %xp8    = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %xo8
  %so8    = shl i64 %b8_64, 6  ; b8 * 64
  %sp8    = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %so8

  ; Tile 0: 16B low + 16B high x_i8 -> 4x chained sudot4 for Gate & Up!
  %pxl0   = getelementptr inbounds i8, ptr addrspace(1) %xp8, i64 %kl0_64
  %pxh0   = getelementptr inbounds i8, ptr addrspace(1) %xp8, i64 %kh0_64
  %xl0    = load <4 x i32>, ptr addrspace(1) %pxl0, align 16
  %xh0    = load <4 x i32>, ptr addrspace(1) %pxh0, align 16
  %psl0   = getelementptr inbounds float, ptr addrspace(1) %sp8, i64 %qbl0_64
  %psh0   = getelementptr inbounds float, ptr addrspace(1) %sp8, i64 %qbh0_64
  %sl0    = load float, ptr addrspace(1) %psl0, align 4
  %sh0    = load float, ptr addrspace(1) %psh0, align 4

  %gl0    = call <4 x i32> @i4_lo_to_i8(<4 x i32> %rg_t0)
  %gh0    = call <4 x i32> @i4_hi_to_i8(<4 x i32> %rg_t0)
  %ul0    = call <4 x i32> @i4_lo_to_i8(<4 x i32> %ru_t0)
  %uh0    = call <4 x i32> @i4_hi_to_i8(<4 x i32> %ru_t0)

  %dg0l_i = call i32 @sdot4_chain4(<4 x i32> %gl0, <4 x i32> %xl0)
  %dg0h_i = call i32 @sdot4_chain4(<4 x i32> %gh0, <4 x i32> %xh0)
  %du0l_i = call i32 @sdot4_chain4(<4 x i32> %ul0, <4 x i32> %xl0)
  %du0h_i = call i32 @sdot4_chain4(<4 x i32> %uh0, <4 x i32> %xh0)

  %dg0l_f = sitofp i32 %dg0l_i to float
  %dg0h_f = sitofp i32 %dg0h_i to float
  %du0l_f = sitofp i32 %du0l_i to float
  %du0h_f = sitofp i32 %du0h_i to float

  %tg0a   = fmul float %sl0, %dg0l_f
  %tg0    = call float @llvm.fma.f32(float %sh0, float %dg0h_f, float %tg0a)
  %ag0    = fmul float %dg_t0, %tg0
  %tu0a   = fmul float %sl0, %du0l_f
  %tu0    = call float @llvm.fma.f32(float %sh0, float %du0h_f, float %tu0a)
  %au0    = fmul float %du_t0, %tu0

  ; Tile 1
  %pxl1   = getelementptr inbounds i8, ptr addrspace(1) %xp8, i64 %kl1_64
  %pxh1   = getelementptr inbounds i8, ptr addrspace(1) %xp8, i64 %kh1_64
  %xl1    = load <4 x i32>, ptr addrspace(1) %pxl1, align 16
  %xh1    = load <4 x i32>, ptr addrspace(1) %pxh1, align 16
  %psl1   = getelementptr inbounds float, ptr addrspace(1) %sp8, i64 %qbl1_64
  %psh1   = getelementptr inbounds float, ptr addrspace(1) %sp8, i64 %qbh1_64
  %sl1    = load float, ptr addrspace(1) %psl1, align 4
  %sh1    = load float, ptr addrspace(1) %psh1, align 4

  %gl1    = call <4 x i32> @i4_lo_to_i8(<4 x i32> %rg_t1)
  %gh1    = call <4 x i32> @i4_hi_to_i8(<4 x i32> %rg_t1)
  %ul1    = call <4 x i32> @i4_lo_to_i8(<4 x i32> %ru_t1)
  %uh1    = call <4 x i32> @i4_hi_to_i8(<4 x i32> %ru_t1)

  %dg1l_i = call i32 @sdot4_chain4(<4 x i32> %gl1, <4 x i32> %xl1)
  %dg1h_i = call i32 @sdot4_chain4(<4 x i32> %gh1, <4 x i32> %xh1)
  %du1l_i = call i32 @sdot4_chain4(<4 x i32> %ul1, <4 x i32> %xl1)
  %du1h_i = call i32 @sdot4_chain4(<4 x i32> %uh1, <4 x i32> %xh1)

  %dg1l_f = sitofp i32 %dg1l_i to float
  %dg1h_f = sitofp i32 %dg1h_i to float
  %du1l_f = sitofp i32 %du1l_i to float
  %du1h_f = sitofp i32 %du1h_i to float

  %tg1a   = fmul float %sl1, %dg1l_f
  %tg1    = call float @llvm.fma.f32(float %sh1, float %dg1h_f, float %tg1a)
  %ag1    = call float @llvm.fma.f32(float %dg_t1, float %tg1, float %ag0)
  %tu1a   = fmul float %sl1, %du1l_f
  %tu1    = call float @llvm.fma.f32(float %sh1, float %du1h_f, float %tu1a)
  %au1    = call float @llvm.fma.f32(float %du_t1, float %tu1, float %au0)

  %sg     = call float @w32_sum(float %ag1)
  %su     = call float @w32_sum(float %au1)
  br i1 %is0, label %mst, label %mnext

mst:
  %yb_t   = shl i64 %b8_64, 12 ; b8 * 4096
  %ys_t   = shl i64 %sl8_64, 9 ; sl8 * 512
  %yo0    = add i64 %yb_t, %ys_t
  %yo     = add i64 %yo0, %r64
  %pyg    = getelementptr inbounds float, ptr addrspace(1) %yg_batch, i64 %yo
  %pyu    = getelementptr inbounds float, ptr addrspace(1) %yu_batch, i64 %yo
  store float %sg, ptr addrspace(1) %pyg, align 4
  store float %su, ptr addrspace(1) %pyu, align 4
  br label %mnext

mnext:
  %m8_m1   = sub i32 %m8, 1
  %m8_next = and i32 %m8, %m8_m1
  br label %mloop

exit:
  ret void
}

; Track B6: Fused Pre-su FWHT128 + Q8 Quantize (mode_128=0: per-32 Q8, mode_128=1: per-128 Q8)
; Eliminates 40 k_fwht + 40 quant_q8 launches/barriers & e->x_rot VRAM traffic!
; Grid: (B * (dim / 128)) * 32, WG = 32
define amdgpu_kernel void @fwht128_pre_su_q8_w32(
    ptr addrspace(1) noalias readonly %in_x,
    ptr addrspace(1) noalias readonly %sign_f16,
    ptr addrspace(1) noalias writeonly %out_i8,
    ptr addrspace(1) noalias writeonly %out_sc,
    i32 %dim,
    i32 %mode_128) #1 {
entry:
  %lane    = call i32 @llvm.amdgcn.workitem.id.x()
  %blk     = call i32 @llvm.amdgcn.workgroup.id.x()
  %blks_v  = lshr i32 %dim, 7
  %local_b = urem i32 %blk, %blks_v
  %g_off   = shl i32 %blk, 7
  %s_off   = shl i32 %local_b, 7
  %l4      = shl i32 %lane, 2
  %g_idx   = add i32 %g_off, %l4
  %s_idx   = add i32 %s_off, %l4
  %g64     = zext i32 %g_idx to i64
  %s64     = zext i32 %s_idx to i64

  %px  = getelementptr inbounds float, ptr addrspace(1) %in_x, i64 %g64
  %v4  = load <4 x float>, ptr addrspace(1) %px, align 16
  %ps  = getelementptr inbounds half, ptr addrspace(1) %sign_f16, i64 %s64
  %sh4 = load <4 x half>, ptr addrspace(1) %ps, align 8
  %sf4 = fpext <4 x half> %sh4 to <4 x float>
  %inm = fmul <4 x float> %v4, %sf4
  %res = call fastcc <4 x float> @fwht128_vec4(<4 x float> %inm, i32 %lane)

  %r0 = extractelement <4 x float> %res, i32 0
  %r1 = extractelement <4 x float> %res, i32 1
  %r2 = extractelement <4 x float> %res, i32 2
  %r3 = extractelement <4 x float> %res, i32 3
  %a0 = call float @llvm.fabs.f32(float %r0)
  %a1 = call float @llvm.fabs.f32(float %r1)
  %a2 = call float @llvm.fabs.f32(float %r2)
  %a3 = call float @llvm.fabs.f32(float %r3)
  %m01 = call float @llvm.maxnum.f32(float %a0, float %a1)
  %m23 = call float @llvm.maxnum.f32(float %a2, float %a3)
  %ml  = call float @llvm.maxnum.f32(float %m01, float %m23)

  %is128 = icmp ne i32 %mode_128, 0
  br i1 %is128, label %q128, label %q32

q128:
  %amx128 = call float @w32_max(float %ml)
  br label %quant

q32:
  %amx32 = call fastcc float @w8_max(float %ml)
  br label %quant

quant:
  %amx  = phi float [ %amx128, %q128 ], [ %amx32, %q32 ]
  %sc   = fdiv float %amx, 127.0
  %gt0  = fcmp ogt float %amx, 0.0
  %isc0 = fdiv float 127.0, %amx
  %isc  = select i1 %gt0, float %isc0, float 0.0

  %q0f = fmul float %r0, %isc
  %q0r = call float @llvm.rint.f32(float %q0f)
  %q0c = call float @llvm.minnum.f32(float %q0r, float 127.0)
  %q0d = call float @llvm.maxnum.f32(float %q0c, float -127.0)
  %q0i = fptosi float %q0d to i32
  %q0b = trunc i32 %q0i to i8

  %q1f = fmul float %r1, %isc
  %q1r = call float @llvm.rint.f32(float %q1f)
  %q1c = call float @llvm.minnum.f32(float %q1r, float 127.0)
  %q1d = call float @llvm.maxnum.f32(float %q1c, float -127.0)
  %q1i = fptosi float %q1d to i32
  %q1b = trunc i32 %q1i to i8

  %q2f = fmul float %r2, %isc
  %q2r = call float @llvm.rint.f32(float %q2f)
  %q2c = call float @llvm.minnum.f32(float %q2r, float 127.0)
  %q2d = call float @llvm.maxnum.f32(float %q2c, float -127.0)
  %q2i = fptosi float %q2d to i32
  %q2b = trunc i32 %q2i to i8

  %q3f = fmul float %r3, %isc
  %q3r = call float @llvm.rint.f32(float %q3f)
  %q3c = call float @llvm.minnum.f32(float %q3r, float 127.0)
  %q3d = call float @llvm.maxnum.f32(float %q3c, float -127.0)
  %q3i = fptosi float %q3d to i32
  %q3b = trunc i32 %q3i to i8

  %v0 = insertelement <4 x i8> undef, i8 %q0b, i32 0
  %v1 = insertelement <4 x i8> %v0,   i8 %q1b, i32 1
  %v2 = insertelement <4 x i8> %v1,   i8 %q2b, i32 2
  %v3 = insertelement <4 x i8> %v2,   i8 %q3b, i32 3
  %pi = getelementptr inbounds i8, ptr addrspace(1) %out_i8, i64 %g64
  store <4 x i8> %v3, ptr addrspace(1) %pi, align 4

  br i1 %is128, label %ws128, label %ws32

ws128:
  %l0 = icmp eq i32 %lane, 0
  br i1 %l0, label %wr128, label %done
wr128:
  %blk64 = zext i32 %blk to i64
  %ps128 = getelementptr inbounds float, ptr addrspace(1) %out_sc, i64 %blk64
  store float %sc, ptr addrspace(1) %ps128, align 4
  br label %done

ws32:
  %l7 = and i32 %lane, 7
  %is_l7 = icmp eq i32 %l7, 0
  br i1 %is_l7, label %wr32, label %done
wr32:
  %b4 = shl i32 %blk, 2
  %sub = lshr i32 %lane, 3
  %sidx = add i32 %b4, %sub
  %sidx64 = zext i32 %sidx to i64
  %ps32 = getelementptr inbounds float, ptr addrspace(1) %out_sc, i64 %sidx64
  store float %sc, ptr addrspace(1) %ps32, align 4
  br label %done

done:
  ret void
}

; Track B6: 4-Row-Per-Wave MoE Down I4R128 Grouped Batch (B=2..8, N=2048, K=512) using v_dot4_i32_iu8!
; 4x fewer WGs (6,144 vs 24,576), 4x fewer x_i8/x_sc/slot_map loads, 128-bit <4 x float> output store!
; All 4 rows' I4R128 weights loaded & unpacked ONCE outside mloop (zero unpack in mloop!)
; Grid: ((max_u*512+3)/4)*128, WG: 128
define amdgpu_kernel void @gemm_jko_i4r128_exps_sdot4_down_w32(
    ptr addrspace(1) noalias readonly %w_nibbles,
    ptr addrspace(1) noalias readonly %w_scales,
    ptr addrspace(1) noalias readonly %uniq_eids,
    ptr addrspace(1) noalias readonly %tok_masks,
    ptr addrspace(1) noalias readonly %slot_map,
    ptr addrspace(1) noalias readonly %n_uniq_ptr,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias writeonly %y_batch) #5 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %g0    = shl i32 %gid, 2
  %idx   = add i32 %g0, %wave
  %n_u   = load i32, ptr addrspace(1) %n_uniq_ptr, align 4
  %totN  = shl i32 %n_u, 9 ; n_u * 512 (each wave does 4 rows -> 2048!)
  %ok    = icmp ult i32 %idx, %totN
  br i1 %ok, label %setup, label %exit

setup:
  %u      = lshr i32 %idx, 9
  %rq     = and i32 %idx, 511
  %r0     = shl i32 %rq, 2
  %u64    = zext i32 %u to i64
  %peid   = getelementptr inbounds i32, ptr addrspace(1) %uniq_eids, i64 %u64
  %pmsk   = getelementptr inbounds i32, ptr addrspace(1) %tok_masks, i64 %u64
  %eid    = load i32, ptr addrspace(1) %peid, align 4
  %mask0  = load i32, ptr addrspace(1) %pmsk, align 4

  %eid64  = zext i32 %eid to i64
  %r0_64  = zext i32 %r0 to i64
  %er     = shl i64 %eid64, 11 ; eid * 2048
  %row_g  = add i64 %er, %r0_64
  %blk_g  = shl i64 %row_g, 2  ; * 4 blocks (K=512)
  %nib_g  = shl i64 %blk_g, 6  ; * 64 bytes/block (256 bytes/row!)

  %sb4    = lshr i32 %lane, 3  ; 0..3
  %ch4    = and i32 %lane, 7   ; 0..7
  %sb4_64 = zext i32 %sb4 to i64
  %lb8    = shl i32 %lane, 3   ; lane * 8
  %lb8_64 = zext i32 %lb8 to i64

  %wn_r0  = getelementptr inbounds i8, ptr addrspace(1) %w_nibbles, i64 %nib_g
  %ws_r0  = getelementptr inbounds half, ptr addrspace(1) %w_scales, i64 %blk_g

  ; Row 0
  %pw0    = getelementptr inbounds i8, ptr addrspace(1) %wn_r0, i64 %lb8_64
  %v0     = load <2 x i32>, ptr addrspace(1) %pw0, align 8
  %pws0   = getelementptr inbounds half, ptr addrspace(1) %ws_r0, i64 %sb4_64
  %dh0    = load half, ptr addrspace(1) %pws0, align 2
  %df0    = fpext half %dh0 to float
  ; Row 1 (+256B nibbles, +4 half scales)
  %pw1    = getelementptr inbounds i8, ptr addrspace(1) %pw0, i64 256
  %v1     = load <2 x i32>, ptr addrspace(1) %pw1, align 8
  %pws1   = getelementptr inbounds half, ptr addrspace(1) %pws0, i64 4
  %dh1    = load half, ptr addrspace(1) %pws1, align 2
  %df1    = fpext half %dh1 to float
  ; Row 2 (+512B nibbles, +8 half scales)
  %pw2    = getelementptr inbounds i8, ptr addrspace(1) %pw0, i64 512
  %v2     = load <2 x i32>, ptr addrspace(1) %pw2, align 8
  %pws2   = getelementptr inbounds half, ptr addrspace(1) %pws0, i64 8
  %dh2    = load half, ptr addrspace(1) %pws2, align 2
  %df2    = fpext half %dh2 to float
  ; Row 3 (+768B nibbles, +12 half scales)
  %pw3    = getelementptr inbounds i8, ptr addrspace(1) %pw0, i64 768
  %v3     = load <2 x i32>, ptr addrspace(1) %pw3, align 8
  %pws3   = getelementptr inbounds half, ptr addrspace(1) %pws0, i64 12
  %dh3    = load half, ptr addrspace(1) %pws3, align 2
  %df3    = fpext half %dh3 to float

  %rw0a = extractelement <2 x i32> %v0, i32 0
  %rw0b = extractelement <2 x i32> %v0, i32 1
  %w0l0 = call i32 @i4_lo_to_i8_1(i32 %rw0a)
  %w0l1 = call i32 @i4_lo_to_i8_1(i32 %rw0b)
  %w0h0 = call i32 @i4_hi_to_i8_1(i32 %rw0a)
  %w0h1 = call i32 @i4_hi_to_i8_1(i32 %rw0b)

  %rw1a = extractelement <2 x i32> %v1, i32 0
  %rw1b = extractelement <2 x i32> %v1, i32 1
  %w1l0 = call i32 @i4_lo_to_i8_1(i32 %rw1a)
  %w1l1 = call i32 @i4_lo_to_i8_1(i32 %rw1b)
  %w1h0 = call i32 @i4_hi_to_i8_1(i32 %rw1a)
  %w1h1 = call i32 @i4_hi_to_i8_1(i32 %rw1b)

  %rw2a = extractelement <2 x i32> %v2, i32 0
  %rw2b = extractelement <2 x i32> %v2, i32 1
  %w2l0 = call i32 @i4_lo_to_i8_1(i32 %rw2a)
  %w2l1 = call i32 @i4_lo_to_i8_1(i32 %rw2b)
  %w2h0 = call i32 @i4_hi_to_i8_1(i32 %rw2a)
  %w2h1 = call i32 @i4_hi_to_i8_1(i32 %rw2b)

  %rw3a = extractelement <2 x i32> %v3, i32 0
  %rw3b = extractelement <2 x i32> %v3, i32 1
  %w3l0 = call i32 @i4_lo_to_i8_1(i32 %rw3a)
  %w3l1 = call i32 @i4_lo_to_i8_1(i32 %rw3b)
  %w3h0 = call i32 @i4_hi_to_i8_1(i32 %rw3a)
  %w3h1 = call i32 @i4_hi_to_i8_1(i32 %rw3b)

  %k_b    = shl i32 %sb4, 7
  %c8     = shl i32 %ch4, 3
  %kl     = add i32 %k_b, %c8
  %kl64   = zext i32 %kl to i64
  %kh64   = add i64 %kl64, 64

  %sb_q   = shl i32 %sb4, 2
  %ch_q   = lshr i32 %ch4, 2
  %qbl    = add i32 %sb_q, %ch_q
  %qbl64  = zext i32 %qbl to i64
  %qbh64  = add i64 %qbl64, 2
  %u8     = shl i64 %u64, 5
  %is0    = icmp eq i32 %lane, 0
  br label %mloop

mloop:
  %m8  = phi i32 [ %mask0, %setup ], [ %m8_next, %mnext ]
  %cm8 = icmp ne i32 %m8, 0
  br i1 %cm8, label %mbody, label %exit

mbody:
  %b8     = call i32 @llvm.cttz.i32(i32 %m8, i1 true)
  %b8_64  = zext i32 %b8 to i64
  %sm8_i  = add i64 %u8, %b8_64
  %psm8   = getelementptr inbounds i32, ptr addrspace(1) %slot_map, i64 %sm8_i
  %sl8    = load i32, ptr addrspace(1) %psm8, align 4
  %sl8_64 = zext i32 %sl8 to i64

  %b8x8   = shl i64 %b8_64, 3
  %es     = add i64 %b8x8, %sl8_64
  %xo     = shl i64 %es, 9 ; es * 512
  %so     = shl i64 %es, 4 ; es * 16
  %xp     = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %xo
  %sp     = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %so

  %pxl    = getelementptr inbounds i8, ptr addrspace(1) %xp, i64 %kl64
  %pxh    = getelementptr inbounds i8, ptr addrspace(1) %xp, i64 %kh64
  %xlv    = load <2 x i32>, ptr addrspace(1) %pxl, align 8
  %xhv    = load <2 x i32>, ptr addrspace(1) %pxh, align 8
  %xl0    = extractelement <2 x i32> %xlv, i32 0
  %xl1    = extractelement <2 x i32> %xlv, i32 1
  %xh0    = extractelement <2 x i32> %xhv, i32 0
  %xh1    = extractelement <2 x i32> %xhv, i32 1

  %psl    = getelementptr inbounds float, ptr addrspace(1) %sp, i64 %qbl64
  %psh    = getelementptr inbounds float, ptr addrspace(1) %sp, i64 %qbh64
  %sl     = load float, ptr addrspace(1) %psl, align 4
  %sh     = load float, ptr addrspace(1) %psh, align 4

  ; Row 0
  %d0l0 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w0l0, i1 true, i32 %xl0, i32 0, i1 false)
  %d0l1 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w0l1, i1 true, i32 %xl1, i32 %d0l0, i1 false)
  %d0h0 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w0h0, i1 true, i32 %xh0, i32 0, i1 false)
  %d0h1 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w0h1, i1 true, i32 %xh1, i32 %d0h0, i1 false)
  %f0l  = sitofp i32 %d0l1 to float
  %f0h  = sitofp i32 %d0h1 to float
  %t0a  = fmul float %sl, %f0l
  %t0b  = call float @llvm.fma.f32(float %sh, float %f0h, float %t0a)
  %val0 = fmul float %df0, %t0b
  %sum0 = call float @w32_sum(float %val0)

  ; Row 1
  %d1l0 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w1l0, i1 true, i32 %xl0, i32 0, i1 false)
  %d1l1 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w1l1, i1 true, i32 %xl1, i32 %d1l0, i1 false)
  %d1h0 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w1h0, i1 true, i32 %xh0, i32 0, i1 false)
  %d1h1 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w1h1, i1 true, i32 %xh1, i32 %d1h0, i1 false)
  %f1l  = sitofp i32 %d1l1 to float
  %f1h  = sitofp i32 %d1h1 to float
  %t1a  = fmul float %sl, %f1l
  %t1b  = call float @llvm.fma.f32(float %sh, float %f1h, float %t1a)
  %val1 = fmul float %df1, %t1b
  %sum1 = call float @w32_sum(float %val1)

  ; Row 2
  %d2l0 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w2l0, i1 true, i32 %xl0, i32 0, i1 false)
  %d2l1 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w2l1, i1 true, i32 %xl1, i32 %d2l0, i1 false)
  %d2h0 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w2h0, i1 true, i32 %xh0, i32 0, i1 false)
  %d2h1 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w2h1, i1 true, i32 %xh1, i32 %d2h0, i1 false)
  %f2l  = sitofp i32 %d2l1 to float
  %f2h  = sitofp i32 %d2h1 to float
  %t2a  = fmul float %sl, %f2l
  %t2b  = call float @llvm.fma.f32(float %sh, float %f2h, float %t2a)
  %val2 = fmul float %df2, %t2b
  %sum2 = call float @w32_sum(float %val2)

  ; Row 3
  %d3l0 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w3l0, i1 true, i32 %xl0, i32 0, i1 false)
  %d3l1 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w3l1, i1 true, i32 %xl1, i32 %d3l0, i1 false)
  %d3h0 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w3h0, i1 true, i32 %xh0, i32 0, i1 false)
  %d3h1 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w3h1, i1 true, i32 %xh1, i32 %d3h0, i1 false)
  %f3l  = sitofp i32 %d3l1 to float
  %f3h  = sitofp i32 %d3h1 to float
  %t3a  = fmul float %sl, %f3l
  %t3b  = call float @llvm.fma.f32(float %sh, float %f3h, float %t3a)
  %val3 = fmul float %df3, %t3b
  %sum3 = call float @w32_sum(float %val3)

  br i1 %is0, label %mst, label %mnext

mst:
  %yo0  = shl i64 %es, 11 ; es * 2048
  %yo   = add i64 %yo0, %r0_64
  %py   = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %yo
  %o0   = insertelement <4 x float> undef, float %sum0, i32 0
  %o1   = insertelement <4 x float> %o0,   float %sum1, i32 1
  %o2   = insertelement <4 x float> %o1,   float %sum2, i32 2
  %o3   = insertelement <4 x float> %o2,   float %sum3, i32 3
  store <4 x float> %o3, ptr addrspace(1) %py, align 16
  br label %mnext

mnext:
  %m8_m1   = sub i32 %m8, 1
  %m8_next = and i32 %m8, %m8_m1
  br label %mloop

exit:
  ret void
}

; ============================================================================
; Stage 10A: Chunked WY-Form FP16 WMMA Gated DeltaNet (FlashLinearAttention!)
; ============================================================================
; Register-only Wave32 WMMA D-layout (<8 x float>, row=2*i+(L>>4), col=L&15) ->
; WMMA B-layout (<16 x half>, k=0..15, col=L&15) using 4 permlanex16 shuffles!
; ZERO LDS, ZERO BARRIERS!
define internal <16 x half> @d8f_to_b16h(<8 x float> %d, i32 %half) alwaysinline {
entry:
  %h8  = fptrunc <8 x float> %d to <8 x half>
  %p4  = bitcast <8 x half> %h8 to <4 x i32>
  %p0  = extractelement <4 x i32> %p4, i32 0
  %p1  = extractelement <4 x i32> %p4, i32 1
  %p2  = extractelement <4 x i32> %p4, i32 2
  %p3  = extractelement <4 x i32> %p4, i32 3

  %q0  = call i32 @llvm.amdgcn.permlanex16(i32 %p0, i32 %p0, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %q1  = call i32 @llvm.amdgcn.permlanex16(i32 %p1, i32 %p1, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %q2  = call i32 @llvm.amdgcn.permlanex16(i32 %p2, i32 %p2, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %q3  = call i32 @llvm.amdgcn.permlanex16(i32 %p3, i32 %p3, i32 1985229328, i32 -19088744, i1 false, i1 false)

  %is0 = icmp eq i32 %half, 0
  %e0  = select i1 %is0, i32 %p0, i32 %q0
  %e1  = select i1 %is0, i32 %p1, i32 %q1
  %e2  = select i1 %is0, i32 %p2, i32 %q2
  %e3  = select i1 %is0, i32 %p3, i32 %q3
  %o0  = select i1 %is0, i32 %q0, i32 %p0
  %o1  = select i1 %is0, i32 %q1, i32 %p1
  %o2  = select i1 %is0, i32 %q2, i32 %p2
  %o3  = select i1 %is0, i32 %q3, i32 %p3

  %ev0 = insertelement <4 x i32> undef, i32 %e0, i32 0
  %ev1 = insertelement <4 x i32> %ev0,  i32 %e1, i32 1
  %ev2 = insertelement <4 x i32> %ev1,  i32 %e2, i32 2
  %ev3 = insertelement <4 x i32> %ev2,  i32 %e3, i32 3
  %ov0 = insertelement <4 x i32> undef, i32 %o0, i32 0
  %ov1 = insertelement <4 x i32> %ov0,  i32 %o1, i32 1
  %ov2 = insertelement <4 x i32> %ov1,  i32 %o2, i32 2
  %ov3 = insertelement <4 x i32> %ov2,  i32 %o3, i32 3

  %eh  = bitcast <4 x i32> %ev3 to <8 x half>
  %oh  = bitcast <4 x i32> %ov3 to <8 x half>
  %res = shufflevector <8 x half> %eh, <8 x half> %oh,
         <16 x i32> <i32 0, i32 8, i32 1, i32 9, i32 2, i32 10, i32 3, i32 11,
                     i32 4, i32 12, i32 5, i32 13, i32 6, i32 14, i32 7, i32 15>
  ret <16 x half> %res
}

@lds_wy_q   = internal addrspace(3) global [16 x [136 x half]] undef, align 16
@lds_wy_k   = internal addrspace(3) global [16 x [136 x half]] undef, align 16
@lds_wy_m   = internal addrspace(3) global [16 x [16 x float]] undef, align 16
@lds_wy_t   = internal addrspace(3) global [16 x [16 x float]] undef, align 16
@lds_wy_g   = internal addrspace(3) global [16 x float] undef, align 16
@lds_wy_b   = internal addrspace(3) global [16 x float] undef, align 16

; Kernel 10A-1: Parallel Chunk WY Prep (C = 16, 100% parallel over all chunks x 32 heads!)
; Grid: (num_chunks * 32) * 32, WG: 32 (gid = chunk * 32 + head)
define amdgpu_kernel void @gdn_wy_prep16_w32(
    ptr addrspace(1) noalias readonly %qkv_silu,
    ptr addrspace(1) noalias readonly %ba_64,
    ptr addrspace(1) noalias readonly %ssm_dt,
    ptr addrspace(1) noalias readonly %ssm_a,
    ptr addrspace(1) noalias writeonly %wy_w,
    ptr addrspace(1) noalias writeonly %wy_q,
    ptr addrspace(1) noalias writeonly %wy_kt,
    ptr addrspace(1) noalias writeonly %wy_u,
    ptr addrspace(1) noalias writeonly %wy_a,
    ptr addrspace(1) noalias writeonly %wy_ge,
    i32 %B,
    float %eps) #6 {
entry:
  %lane  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %cid   = lshr i32 %gid, 5
  %h     = and i32 %gid, 31
  %cbase = shl i32 %cid, 4
  %col   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4
  %l4    = shl i32 %lane, 2
  %l4_64 = zext i32 %l4 to i64

  %h64   = zext i32 %h to i64
  %hqk   = and i32 %h, 15
  %hq128 = shl i32 %hqk, 7
  %qb0   = add i32 %hq128, %l4
  %kb0   = add i32 %qb0, 2048
  %qb64  = zext i32 %qb0 to i64
  %kb64  = zext i32 %kb0 to i64
  %h128  = shl i64 %h64, 7
  %vb0   = add i64 %h128, %l4_64
  %vb64  = add i64 %vb0, 4096

  %pdt   = getelementptr inbounds float, ptr addrspace(1) %ssm_dt, i64 %h64
  %psa   = getelementptr inbounds float, ptr addrspace(1) %ssm_a,  i64 %h64
  %dt_v  = load float, ptr addrspace(1) %pdt, align 4
  %sa_v  = load float, ptr addrspace(1) %psa, align 4
  %ah64  = add i64 %h64, 32
  br label %load_loop

load_loop:
  %t    = phi i32 [ 0, %entry ], [ %tn, %load_next ]
  %gacc = phi float [ 0.0, %entry ], [ %gacc_n, %load_next ]
  %ct   = icmp ult i32 %t, 16
  br i1 %ct, label %load_body, label %load_done

load_body:
  %tg   = add i32 %cbase, %t
  %vld  = icmp ult i32 %tg, %B
  br i1 %vld, label %load_vld, label %load_pad

load_vld:
  %tg64 = zext i32 %tg to i64
  %t8k  = shl i64 %tg64, 13
  %t64  = shl i64 %tg64, 6
  %qo   = add i64 %t8k, %qb64
  %ko   = add i64 %t8k, %kb64
  %pq   = getelementptr inbounds float, ptr addrspace(1) %qkv_silu, i64 %qo
  %pk   = getelementptr inbounds float, ptr addrspace(1) %qkv_silu, i64 %ko
  %qv   = load <4 x float>, ptr addrspace(1) %pq, align 16
  %kv   = load <4 x float>, ptr addrspace(1) %pk, align 16

  %q2l  = call float @dot4_f32(<4 x float> %qv, <4 x float> %qv)
  %q2t  = call float @w32_sum(float %q2l)
  %q2e  = call float @llvm.maxnum.f32(float %q2t, float %eps)
  %qsq  = call float @llvm.sqrt.f32(float %q2e)
  %qiv  = fdiv arcp float 0x3FB6A09E60000000, %qsq
  %qi0  = insertelement <4 x float> undef, float %qiv, i32 0
  %qis  = shufflevector <4 x float> %qi0, <4 x float> undef, <4 x i32> zeroinitializer
  %qn   = fmul <4 x float> %qv, %qis

  %k2l  = call float @dot4_f32(<4 x float> %kv, <4 x float> %kv)
  %k2t  = call float @w32_sum(float %k2l)
  %k2e  = call float @llvm.maxnum.f32(float %k2t, float %eps)
  %ksq  = call float @llvm.sqrt.f32(float %k2e)
  %kiv  = call float @llvm.amdgcn.rcp.f32(float %ksq)
  %ki0  = insertelement <4 x float> undef, float %kiv, i32 0
  %kis  = shufflevector <4 x float> %ki0, <4 x float> undef, <4 x i32> zeroinitializer
  %kn   = fmul <4 x float> %kv, %kis

  %qh   = fptrunc <4 x float> %qn to <4 x half>
  %kh   = fptrunc <4 x float> %kn to <4 x half>

  %bo   = add i64 %t64, %h64
  %ao   = add i64 %t64, %ah64
  %pbr  = getelementptr inbounds float, ptr addrspace(1) %ba_64, i64 %bo
  %par  = getelementptr inbounds float, ptr addrspace(1) %ba_64, i64 %ao
  %brw  = load float, ptr addrspace(1) %pbr, align 4
  %arw  = load float, ptr addrspace(1) %par, align 4
  %btv  = call float @sigmoid_f32(float %brw)
  %ab   = fadd float %arw, %dt_v
  %abg  = fcmp ogt float %ab, 20.0
  %abe  = call float @fast_exp(float %ab)
  %ab1  = fadd float 1.0, %abe
  %abl  = call float @fast_log(float %ab1)
  %asp  = select i1 %abg, float %ab, float %abl
  %gv   = fmul float %asp, %sa_v
  %ga_v = fadd float %gacc, %gv
  br label %load_st

load_pad:
  br label %load_st

load_st:
  %qh_s   = phi <4 x half> [ %qh, %load_vld ], [ zeroinitializer, %load_pad ]
  %kh_s   = phi <4 x half> [ %kh, %load_vld ], [ zeroinitializer, %load_pad ]
  %bt_s   = phi float [ %btv, %load_vld ], [ 0.0, %load_pad ]
  %gacc_n = phi float [ %ga_v, %load_vld ], [ %gacc, %load_pad ]

  %lq = getelementptr inbounds [16 x [136 x half]], ptr addrspace(3) @lds_wy_q, i32 0, i32 %t, i32 %l4
  %lk = getelementptr inbounds [16 x [136 x half]], ptr addrspace(3) @lds_wy_k, i32 0, i32 %t, i32 %l4
  store <4 x half> %qh_s, ptr addrspace(3) %lq, align 8
  store <4 x half> %kh_s, ptr addrspace(3) %lk, align 8
  %is0_ld = icmp eq i32 %lane, 0
  br i1 %is0_ld, label %st_gb, label %load_next

st_gb:
  %pg_l = getelementptr inbounds [16 x float], ptr addrspace(3) @lds_wy_g, i32 0, i32 %t
  %pb_l = getelementptr inbounds [16 x float], ptr addrspace(3) @lds_wy_b, i32 0, i32 %t
  store float %gacc_n, ptr addrspace(3) %pg_l, align 4
  store float %bt_s,   ptr addrspace(3) %pb_l, align 4
  br label %load_next

load_next:
  %tn = add i32 %t, 1
  br label %load_loop

load_done:
  call void @wg_barrier()
  %gid64 = zext i32 %gid to i64
  %pg15  = getelementptr inbounds [16 x float], ptr addrspace(3) @lds_wy_g, i32 0, i32 15
  %g15   = load float, ptr addrspace(3) %pg15, align 4
  %e_ge  = call float @fast_exp(float %g15)
  %is0_ge = icmp eq i32 %lane, 0
  br i1 %is0_ge, label %wr_ge, label %gram_init

wr_ge:
  %pge = getelementptr inbounds float, ptr addrspace(1) %wy_ge, i64 %gid64
  store float %e_ge, ptr addrspace(1) %pge, align 4
  br label %gram_init

gram_init:
  br label %gram_loop

gram_loop:
  %db = phi i32 [ 0, %gram_init ], [ %db_n, %gram_body ]
  %kk = phi <8 x float> [ zeroinitializer, %gram_init ], [ %kk_n, %gram_body ]
  %qk = phi <8 x float> [ zeroinitializer, %gram_init ], [ %qk_n, %gram_body ]
  %cd = icmp ult i32 %db, 8
  br i1 %cd, label %gram_body, label %gram_done

gram_body:
  %d0   = shl i32 %db, 4
  %pk_g = getelementptr inbounds [16 x [136 x half]], ptr addrspace(3) @lds_wy_k, i32 0, i32 %col, i32 %d0
  %pq_g = getelementptr inbounds [16 x [136 x half]], ptr addrspace(3) @lds_wy_q, i32 0, i32 %col, i32 %d0
  %fk   = load <16 x half>, ptr addrspace(3) %pk_g, align 16
  %fq   = load <16 x half>, ptr addrspace(3) %pq_g, align 16
  %kk_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fk, <16 x half> %fk, <8 x float> %kk)
  %qk_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fq, <16 x half> %fk, <8 x float> %qk)
  %db_n = add i32 %db, 1
  br label %gram_loop

gram_done:
  %pg_j   = getelementptr inbounds [16 x float], ptr addrspace(3) @lds_wy_g, i32 0, i32 %col
  %g_j    = load float, ptr addrspace(3) %pg_j, align 4
  %a_base = shl i64 %gid64, 8
  br label %ma_loop

ma_loop:
  %mi = phi i32 [ 0, %gram_done ], [ %mi_n, %ma_body ]
  %cm = icmp ult i32 %mi, 8
  br i1 %cm, label %ma_body, label %ma_done

ma_body:
  %mi2  = shl i32 %mi, 1
  %ri   = add i32 %mi2, %half
  %pg_i = getelementptr inbounds [16 x float], ptr addrspace(3) @lds_wy_g, i32 0, i32 %ri
  %pb_i = getelementptr inbounds [16 x float], ptr addrspace(3) @lds_wy_b, i32 0, i32 %ri
  %g_i  = load float, ptr addrspace(3) %pg_i, align 4
  %b_i  = load float, ptr addrspace(3) %pb_i, align 4
  %dg   = fsub float %g_i, %g_j
  %edg0 = call float @fast_exp(float %dg)

  %kkv  = extractelement <8 x float> %kk, i32 %mi
  %qkv  = extractelement <8 x float> %qk, i32 %mi
  %gt_c = icmp ugt i32 %ri, %col
  %ge_c = icmp uge i32 %ri, %col
  %edg  = select i1 %ge_c, float %edg0, float 0.0
  %av   = fmul float %edg, %qkv
  %mv0  = fmul float %b_i, %edg
  %mv1  = fmul float %mv0, %kkv
  %mv   = select i1 %gt_c, float %mv1, float 0.0

  %pm_w = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @lds_wy_m, i32 0, i32 %ri, i32 %col
  store float %mv, ptr addrspace(3) %pm_w, align 4
  %ah   = fptrunc float %av to half
  %ri16 = shl i32 %ri, 4
  %ao_l = add i32 %ri16, %col
  %ao64 = zext i32 %ao_l to i64
  %ao_g = add i64 %a_base, %ao64
  %pa_g = getelementptr inbounds half, ptr addrspace(1) %wy_a, i64 %ao_g
  store half %ah, ptr addrspace(1) %pa_g, align 2

  %mi_n = add i32 %mi, 1
  br label %ma_loop

ma_done:
  call void @wg_barrier()

  ; Exact 16x16 Unit-Lower-Triangular Inversion T = (I + M)^{-1} in FP32 (columns j=0..15 in parallel!)
  %is_lo16 = icmp ult i32 %lane, 16
  br i1 %is_lo16, label %inv_zero, label %inv_sync

inv_zero:
  %zi = phi i32 [ 0, %ma_done ], [ %zi_n, %inv_zbody ]
  %cz = icmp ult i32 %zi, 16
  br i1 %cz, label %inv_zbody, label %inv_zero_end

inv_zbody:
  %zeq  = icmp eq i32 %zi, %lane
  %zv   = select i1 %zeq, float 1.0, float 0.0
  %pzt  = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @lds_wy_t, i32 0, i32 %zi, i32 %lane
  store float %zv, ptr addrspace(3) %pzt, align 4
  %zi_n = add i32 %zi, 1
  br label %inv_zero

inv_zero_end:
  %ir_start = add i32 %lane, 1
  br label %inv_row_loop

inv_row_loop:
  %ir   = phi i32 [ %ir_start, %inv_zero_end ], [ %ir_n, %inv_row_done ]
  %cir  = icmp ult i32 %ir, 16
  br i1 %cir, label %inv_inner, label %inv_sync

inv_inner:
  %im     = phi i32 [ %lane, %inv_row_loop ], [ %im_n, %inv_inner ]
  %isum   = phi float [ 0.0, %inv_row_loop ], [ %isum_n, %inv_inner ]
  %pm_r   = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @lds_wy_m, i32 0, i32 %ir, i32 %im
  %pt_r   = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @lds_wy_t, i32 0, i32 %im, i32 %lane
  %m_rm   = load float, ptr addrspace(3) %pm_r, align 4
  %t_mj   = load float, ptr addrspace(3) %pt_r, align 4
  %isum_n = call float @llvm.fma.f32(float %m_rm, float %t_mj, float %isum)
  %im_n   = add i32 %im, 1
  %cim    = icmp ult i32 %im_n, %ir
  br i1 %cim, label %inv_inner, label %inv_row_done

inv_row_done:
  %t_neg = fneg float %isum_n
  %pt_w  = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @lds_wy_t, i32 0, i32 %ir, i32 %lane
  store float %t_neg, ptr addrspace(3) %pt_w, align 4
  %ir_n  = add i32 %ir, 1
  br label %inv_row_loop

inv_sync:
  call void @wg_barrier()

  %pt_r0 = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @lds_wy_t, i32 0, i32 %col, i32 0
  %tf0   = load <4 x float>, ptr addrspace(3) %pt_r0, align 16
  %pt_r1 = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @lds_wy_t, i32 0, i32 %col, i32 4
  %tf1   = load <4 x float>, ptr addrspace(3) %pt_r1, align 16
  %pt_r2 = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @lds_wy_t, i32 0, i32 %col, i32 8
  %tf2   = load <4 x float>, ptr addrspace(3) %pt_r2, align 16
  %pt_r3 = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @lds_wy_t, i32 0, i32 %col, i32 12
  %tf3   = load <4 x float>, ptr addrspace(3) %pt_r3, align 16
  %th0   = fptrunc <4 x float> %tf0 to <4 x half>
  %th1   = fptrunc <4 x float> %tf1 to <4 x half>
  %th2   = fptrunc <4 x float> %tf2 to <4 x half>
  %th3   = fptrunc <4 x float> %tf3 to <4 x half>
  %th01  = shufflevector <4 x half> %th0, <4 x half> %th1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %th23  = shufflevector <4 x half> %th2, <4 x half> %th3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %a_t   = shufflevector <8 x half> %th01, <8 x half> %th23, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>

  br i1 %is_lo16, label %sc_comp, label %sc_sync

sc_comp:
  %pg_s = getelementptr inbounds [16 x float], ptr addrspace(3) @lds_wy_g, i32 0, i32 %lane
  %pb_s = getelementptr inbounds [16 x float], ptr addrspace(3) @lds_wy_b, i32 0, i32 %lane
  %gs   = load float, ptr addrspace(3) %pg_s, align 4
  %bs   = load float, ptr addrspace(3) %pb_s, align 4
  %egs  = call float @fast_exp(float %gs)
  %beg  = fmul float %bs, %egs
  %dg15 = fsub float %g15, %gs
  %eg15 = call float @fast_exp(float %dg15)
  %ps0  = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @lds_wy_m, i32 0, i32 0, i32 %lane
  %ps1  = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @lds_wy_m, i32 0, i32 1, i32 %lane
  %ps2  = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @lds_wy_m, i32 0, i32 2, i32 %lane
  store float %egs,  ptr addrspace(3) %ps0, align 4
  store float %beg,  ptr addrspace(3) %ps1, align 4
  store float %eg15, ptr addrspace(3) %ps2, align 4
  br label %sc_sync

sc_sync:
  %g2048  = shl i64 %gid64, 11
  %col16  = shl i32 %col, 4
  %c16_64 = zext i32 %col16 to i64
  %l8_i   = shl i32 %lane, 3
  %l8_64  = zext i32 %l8_i to i64
  %is_h0  = icmp eq i32 %half, 0
  ; Flush wy_q from lds_wy_q first, then reuse lds_wy_q for V (-4 KiB LDS -> +50% CU occupancy!)
  br i1 %is_h0, label %stq_init, label %ldv_init

stq_init:
  %peg_c = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @lds_wy_m, i32 0, i32 0, i32 %col
  %eg_cf = load float, ptr addrspace(3) %peg_c, align 4
  %eg_ch = fptrunc float %eg_cf to half
  %eg0   = insertelement <16 x half> undef, half %eg_ch, i32 0
  %eg16  = shufflevector <16 x half> %eg0, <16 x half> undef, <16 x i32> zeroinitializer
  br label %stq_loop

stq_loop:
  %qb = phi i32 [ 0, %stq_init ], [ %qb_n, %stq_body ]
  %cq = icmp ult i32 %qb, 8
  br i1 %cq, label %stq_body, label %ldv_init

stq_body:
  %qd0   = shl i32 %qb, 4
  %pq_r  = getelementptr inbounds [16 x [136 x half]], ptr addrspace(3) @lds_wy_q, i32 0, i32 %col, i32 %qd0
  %qh16  = load <16 x half>, ptr addrspace(3) %pq_r, align 16
  %qdec  = fmul <16 x half> %qh16, %eg16
  %qbl64 = zext i32 %qb to i64
  %qb256 = shl i64 %qbl64, 8
  %qbo   = add i64 %g2048, %qb256
  %qto   = add i64 %qbo, %c16_64
  %pq_gl = getelementptr inbounds half, ptr addrspace(1) %wy_q, i64 %qto
  store <16 x half> %qdec, ptr addrspace(1) %pq_gl, align 16
  %qb_n  = add i32 %qb, 1
  br label %stq_loop

ldv_init:
  br label %ldv_loop

ldv_loop:
  %tv  = phi i32 [ 0, %ldv_init ], [ %tv_n, %ldv_st ]
  %ctv = icmp ult i32 %tv, 16
  br i1 %ctv, label %ldv_body, label %emit_loop_pre

ldv_body:
  %tgv  = add i32 %cbase, %tv
  %vok  = icmp ult i32 %tgv, %B
  br i1 %vok, label %ldv_vld, label %ldv_st

ldv_vld:
  %tgv64 = zext i32 %tgv to i64
  %tv8k  = shl i64 %tgv64, 13
  %vo_l  = add i64 %tv8k, %vb64
  %pv_l  = getelementptr inbounds float, ptr addrspace(1) %qkv_silu, i64 %vo_l
  %vv_l  = load <4 x float>, ptr addrspace(1) %pv_l, align 16
  %vh_l  = fptrunc <4 x float> %vv_l to <4 x half>
  br label %ldv_st

ldv_st:
  %vh_ls = phi <4 x half> [ %vh_l, %ldv_vld ], [ zeroinitializer, %ldv_body ]
  %lv_s  = getelementptr inbounds [16 x [136 x half]], ptr addrspace(3) @lds_wy_q, i32 0, i32 %tv, i32 %l4
  store <4 x half> %vh_ls, ptr addrspace(3) %lv_s, align 8
  %tv_n  = add i32 %tv, 1
  br label %ldv_loop

emit_loop_pre:
  br label %emit_loop

emit_loop:
  %eb   = phi i32 [ 0, %emit_loop_pre ], [ %eb_n, %emit_next ]
  %ce   = icmp ult i32 %eb, 8
  br i1 %ce, label %emit_body, label %exit

emit_body:
  %ed0  = shl i32 %eb, 4
  %ed_n = add i32 %ed0, %col
  br label %gath_loop

gath_loop:
  %gj  = phi i32 [ 0, %emit_body ], [ %gj_n, %gath_body ]
  %bk  = phi <16 x half> [ undef, %emit_body ], [ %bk_n, %gath_body ]
  %bkt = phi <16 x half> [ undef, %emit_body ], [ %bkt_n, %gath_body ]
  %bv  = phi <16 x half> [ undef, %emit_body ], [ %bv_n, %gath_body ]
  %cg  = icmp ult i32 %gj, 16
  br i1 %cg, label %gath_body, label %gath_done

gath_body:
  %pk_j  = getelementptr inbounds [16 x [136 x half]], ptr addrspace(3) @lds_wy_k, i32 0, i32 %gj, i32 %ed_n
  %pv_j  = getelementptr inbounds [16 x [136 x half]], ptr addrspace(3) @lds_wy_q, i32 0, i32 %gj, i32 %ed_n
  %kh_j  = load half, ptr addrspace(3) %pk_j, align 2
  %vh_j  = load half, ptr addrspace(3) %pv_j, align 2
  %kf_j  = fpext half %kh_j to float
  %vf_j  = fpext half %vh_j to float
  %pbeg  = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @lds_wy_m, i32 0, i32 1, i32 %gj
  %peg15 = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @lds_wy_m, i32 0, i32 2, i32 %gj
  %pbtj  = getelementptr inbounds [16 x float], ptr addrspace(3) @lds_wy_b, i32 0, i32 %gj
  %s_beg = load float, ptr addrspace(3) %pbeg, align 4
  %s_e15 = load float, ptr addrspace(3) %peg15, align 4
  %s_bt  = load float, ptr addrspace(3) %pbtj, align 4
  %ksc   = fmul float %kf_j, %s_beg
  %ktc   = fmul float %kf_j, %s_e15
  %vsc   = fmul float %vf_j, %s_bt
  %ksch  = fptrunc float %ksc to half
  %ktch  = fptrunc float %ktc to half
  %vsch  = fptrunc float %vsc to half
  %bk_n  = insertelement <16 x half> %bk,  half %ksch, i32 %gj
  %bkt_n = insertelement <16 x half> %bkt, half %ktch, i32 %gj
  %bv_n  = insertelement <16 x half> %bv,  half %vsch, i32 %gj
  %gj_n  = add i32 %gj, 1
  br label %gath_loop

gath_done:
  %eb64  = zext i32 %eb to i64
  %eb256 = shl i64 %eb64, 8
  %blk_o = add i64 %g2048, %eb256
  br i1 %is_h0, label %st_qkt, label %do_wu

st_qkt:
  %kt_o  = add i64 %blk_o, %c16_64
  %pkt_g = getelementptr inbounds half, ptr addrspace(1) %wy_kt, i64 %kt_o
  store <16 x half> %bkt, ptr addrspace(1) %pkt_g, align 16
  br label %do_wu

do_wu:
  %wd   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_t, <16 x half> %bk, <8 x float> zeroinitializer)
  %ud   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %a_t, <16 x half> %bv, <8 x float> zeroinitializer)

  %uh8  = fptrunc <8 x float> %ud to <8 x half>
  %uo   = add i64 %blk_o, %l8_64
  %pu_g = getelementptr inbounds half, ptr addrspace(1) %wy_u, i64 %uo
  store <8 x half> %uh8, ptr addrspace(1) %pu_g, align 16

  %wh8  = fptrunc <8 x float> %wd to <8 x half>
  br label %wt_loop

wt_loop:
  %wi = phi i32 [ 0, %do_wu ], [ %wi_n, %wt_body ]
  %cw = icmp ult i32 %wi, 8
  br i1 %cw, label %wt_body, label %wt_done

wt_body:
  %wi2  = shl i32 %wi, 1
  %wri  = add i32 %wi2, %half
  %whv  = extractelement <8 x half> %wh8, i32 %wi
  %pwt  = getelementptr inbounds [16 x [16 x half]], ptr addrspace(3) @lds_wy_t, i32 0, i32 %wri, i32 %col
  store half %whv, ptr addrspace(3) %pwt, align 2
  %wi_n = add i32 %wi, 1
  br label %wt_loop

wt_done:
  br i1 %is_h0, label %st_w, label %emit_next

st_w:
  %pwr  = getelementptr inbounds [16 x [16 x half]], ptr addrspace(3) @lds_wy_t, i32 0, i32 %col, i32 0
  %w16  = load <16 x half>, ptr addrspace(3) %pwr, align 16
  %wo   = add i64 %blk_o, %c16_64
  %pw_g = getelementptr inbounds half, ptr addrspace(1) %wy_w, i64 %wo
  store <16 x half> %w16, ptr addrspace(1) %pw_g, align 16
  br label %emit_next

emit_next:
  %eb_n = add i32 %eb, 1
  br label %emit_loop

exit:
  ret void
}

define internal <8 x float> @load_s_tile_bf16(ptr addrspace(1) %st, i64 %sv_base, i64 %k0, i64 %half64) alwaysinline {
entry:
  %b0 = add i64 %sv_base, %k0
  %p0 = add i64 %b0, %half64
  %g0 = getelementptr inbounds i16, ptr addrspace(1) %st, i64 %p0
  %g1 = getelementptr inbounds i16, ptr addrspace(1) %g0, i64 2
  %g2 = getelementptr inbounds i16, ptr addrspace(1) %g0, i64 4
  %g3 = getelementptr inbounds i16, ptr addrspace(1) %g0, i64 6
  %g4 = getelementptr inbounds i16, ptr addrspace(1) %g0, i64 8
  %g5 = getelementptr inbounds i16, ptr addrspace(1) %g0, i64 10
  %g6 = getelementptr inbounds i16, ptr addrspace(1) %g0, i64 12
  %g7 = getelementptr inbounds i16, ptr addrspace(1) %g0, i64 14
  %u0 = load i16, ptr addrspace(1) %g0, align 2
  %u1 = load i16, ptr addrspace(1) %g1, align 2
  %u2 = load i16, ptr addrspace(1) %g2, align 2
  %u3 = load i16, ptr addrspace(1) %g3, align 2
  %u4 = load i16, ptr addrspace(1) %g4, align 2
  %u5 = load i16, ptr addrspace(1) %g5, align 2
  %u6 = load i16, ptr addrspace(1) %g6, align 2
  %u7 = load i16, ptr addrspace(1) %g7, align 2
  %z0 = zext i16 %u0 to i32
  %z1 = zext i16 %u1 to i32
  %z2 = zext i16 %u2 to i32
  %z3 = zext i16 %u3 to i32
  %z4 = zext i16 %u4 to i32
  %z5 = zext i16 %u5 to i32
  %z6 = zext i16 %u6 to i32
  %z7 = zext i16 %u7 to i32
  %s0 = shl i32 %z0, 16
  %s1 = shl i32 %z1, 16
  %s2 = shl i32 %z2, 16
  %s3 = shl i32 %z3, 16
  %s4 = shl i32 %z4, 16
  %s5 = shl i32 %z5, 16
  %s6 = shl i32 %z6, 16
  %s7 = shl i32 %z7, 16
  %f0 = bitcast i32 %s0 to float
  %f1 = bitcast i32 %s1 to float
  %f2 = bitcast i32 %s2 to float
  %f3 = bitcast i32 %s3 to float
  %f4 = bitcast i32 %s4 to float
  %f5 = bitcast i32 %s5 to float
  %f6 = bitcast i32 %s6 to float
  %f7 = bitcast i32 %s7 to float
  %v0 = insertelement <8 x float> undef, float %f0, i32 0
  %v1 = insertelement <8 x float> %v0,   float %f1, i32 1
  %v2 = insertelement <8 x float> %v1,   float %f2, i32 2
  %v3 = insertelement <8 x float> %v2,   float %f3, i32 3
  %v4 = insertelement <8 x float> %v3,   float %f4, i32 4
  %v5 = insertelement <8 x float> %v4,   float %f5, i32 5
  %v6 = insertelement <8 x float> %v5,   float %f6, i32 6
  %v7 = insertelement <8 x float> %v6,   float %f7, i32 7
  ret <8 x float> %v7
}

define internal void @store_s_tile_bf16(<8 x float> %v, ptr addrspace(1) %st, i64 %sv_base, i64 %k0, i64 %half64) alwaysinline {
entry:
  %b0 = add i64 %sv_base, %k0
  %p0 = add i64 %b0, %half64
  %g0 = getelementptr inbounds i16, ptr addrspace(1) %st, i64 %p0
  %g1 = getelementptr inbounds i16, ptr addrspace(1) %g0, i64 2
  %g2 = getelementptr inbounds i16, ptr addrspace(1) %g0, i64 4
  %g3 = getelementptr inbounds i16, ptr addrspace(1) %g0, i64 6
  %g4 = getelementptr inbounds i16, ptr addrspace(1) %g0, i64 8
  %g5 = getelementptr inbounds i16, ptr addrspace(1) %g0, i64 10
  %g6 = getelementptr inbounds i16, ptr addrspace(1) %g0, i64 12
  %g7 = getelementptr inbounds i16, ptr addrspace(1) %g0, i64 14
  %i8 = bitcast <8 x float> %v to <8 x i32>
  %r8 = add <8 x i32> %i8, <i32 32768, i32 32768, i32 32768, i32 32768, i32 32768, i32 32768, i32 32768, i32 32768>
  %s8 = lshr <8 x i32> %r8, <i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16>
  %b8 = trunc <8 x i32> %s8 to <8 x i16>
  %u0 = extractelement <8 x i16> %b8, i32 0
  %u1 = extractelement <8 x i16> %b8, i32 1
  %u2 = extractelement <8 x i16> %b8, i32 2
  %u3 = extractelement <8 x i16> %b8, i32 3
  %u4 = extractelement <8 x i16> %b8, i32 4
  %u5 = extractelement <8 x i16> %b8, i32 5
  %u6 = extractelement <8 x i16> %b8, i32 6
  %u7 = extractelement <8 x i16> %b8, i32 7
  store i16 %u0, ptr addrspace(1) %g0, align 2
  store i16 %u1, ptr addrspace(1) %g1, align 2
  store i16 %u2, ptr addrspace(1) %g2, align 2
  store i16 %u3, ptr addrspace(1) %g3, align 2
  store i16 %u4, ptr addrspace(1) %g4, align 2
  store i16 %u5, ptr addrspace(1) %g5, align 2
  store i16 %u6, ptr addrspace(1) %g6, align 2
  store i16 %u7, ptr addrspace(1) %g7, align 2
  ret void
}

define internal void @store_gdn_out8(<8 x float> %v, ptr addrspace(1) %out, i32 %cbase, i32 %half, i32 %B, i64 %out_c) alwaysinline {
entry:
  br label %sloop
sloop:
  %i  = phi i32 [ 0, %entry ], [ %in, %snext ]
  %ci = icmp ult i32 %i, 8
  br i1 %ci, label %sbody, label %sdone
sbody:
  %i2 = shl i32 %i, 1
  %tl = add i32 %i2, %half
  %tg = add i32 %cbase, %tl
  %ok = icmp ult i32 %tg, %B
  br i1 %ok, label %swr, label %snext
swr:
  %fv   = extractelement <8 x float> %v, i32 %i
  %tg64 = zext i32 %tg to i64
  %t4k  = shl i64 %tg64, 12
  %oi   = add i64 %t4k, %out_c
  %po   = getelementptr inbounds float, ptr addrspace(1) %out, i64 %oi
  store float %fv, ptr addrspace(1) %po, align 4
  br label %snext
snext:
  %in = add i32 %i, 1
  br label %sloop
sdone:
  ret void
}

; Kernel 10A-2 / Track A12: 4-Wave LDS-Shared Chunked WY FP16 WMMA State Recurrence (C = 16, 4x less DRAM traffic!)
; Grid: (32 * 2) * 128 = 64 WGs (256 waves), WG: 128 (4 waves share wy_w/q/kt/a in 12.5 KiB LDS!)
@lds_wyr_w  = internal addrspace(3) global [128 x <16 x half>] undef, align 32
@lds_wyr_q  = internal addrspace(3) global [128 x <16 x half>] undef, align 32
@lds_wyr_kt = internal addrspace(3) global [128 x <16 x half>] undef, align 32
@lds_wyr_a  = internal addrspace(3) global [16 x <16 x half>] undef, align 32

define amdgpu_kernel void @gdn_wy_recur16_w32(
    ptr addrspace(1) noalias readonly %wy_w,
    ptr addrspace(1) noalias readonly %wy_q,
    ptr addrspace(1) noalias readonly %wy_kt,
    ptr addrspace(1) noalias readonly %wy_u,
    ptr addrspace(1) noalias readonly %wy_a,
    ptr addrspace(1) noalias readonly %wy_ge,
    ptr addrspace(1) readonly %ssm_state_in,
    ptr addrspace(1) writeonly %ssm_state_out,
    ptr addrspace(1) noalias writeonly %gdn_out,
    i32 %B) #11 {
entry:
  %tid    = call i32 @llvm.amdgcn.workitem.id.x() ; 0..63
  %gid    = call i32 @llvm.amdgcn.workgroup.id.x(); 0..127 (h = gid>>2, vt_q = gid&3)
  %wave   = lshr i32 %tid, 5                      ; 0..1
  %lane   = and i32 %tid, 31
  %h      = lshr i32 %gid, 2
  %vth    = and i32 %gid, 3
  %vth2   = shl i32 %vth, 1
  %vt     = add i32 %vth2, %wave                  ; 0..7
  %col    = and i32 %lane, 15
  %half   = lshr i32 %lane, 4

  %h64    = zext i32 %h to i64
  %vt64   = zext i32 %vt to i64
  %vb     = shl i32 %vt, 4
  %v_idx  = add i32 %vb, %col
  %vi64   = zext i32 %v_idx to i64
  %h16k   = shl i64 %h64, 14
  %v128   = shl i64 %vi64, 7
  %sv_base = add i64 %h16k, %v128
  %half64 = zext i32 %half to i64

  %s0_i = call <8 x float> @load_s_tile_bf16(ptr addrspace(1) %ssm_state_in, i64 %sv_base, i64 0,   i64 %half64)
  %s1_i = call <8 x float> @load_s_tile_bf16(ptr addrspace(1) %ssm_state_in, i64 %sv_base, i64 16,  i64 %half64)
  %s2_i = call <8 x float> @load_s_tile_bf16(ptr addrspace(1) %ssm_state_in, i64 %sv_base, i64 32,  i64 %half64)
  %s3_i = call <8 x float> @load_s_tile_bf16(ptr addrspace(1) %ssm_state_in, i64 %sv_base, i64 48,  i64 %half64)
  %s4_i = call <8 x float> @load_s_tile_bf16(ptr addrspace(1) %ssm_state_in, i64 %sv_base, i64 64,  i64 %half64)
  %s5_i = call <8 x float> @load_s_tile_bf16(ptr addrspace(1) %ssm_state_in, i64 %sv_base, i64 80,  i64 %half64)
  %s6_i = call <8 x float> @load_s_tile_bf16(ptr addrspace(1) %ssm_state_in, i64 %sv_base, i64 96,  i64 %half64)
  %s7_i = call <8 x float> @load_s_tile_bf16(ptr addrspace(1) %ssm_state_in, i64 %sv_base, i64 112, i64 %half64)

  %bp15   = add i32 %B, 15
  %n_chk  = lshr i32 %bp15, 4
  %tid16  = shl i32 %tid, 4
  %t16_64 = zext i32 %tid16 to i64
  %is_al  = icmp ult i32 %tid, 16
  %tid64  = add nuw i32 %tid, 64
  %lw_wr  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_w,  i32 0, i32 %tid
  %lq_wr  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_q,  i32 0, i32 %tid
  %lk_wr  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_kt, i32 0, i32 %tid
  %lw_wr1 = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_w,  i32 0, i32 %tid64
  %lq_wr1 = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_q,  i32 0, i32 %tid64
  %lk_wr1 = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_kt, i32 0, i32 %tid64
  %la_wr  = getelementptr inbounds [16 x <16 x half>],  ptr addrspace(3) @lds_wyr_a,  i32 0, i32 %tid

  %c1     = add i32 %col, 16
  %c2     = add i32 %col, 32
  %c3     = add i32 %col, 48
  %c4     = add i32 %col, 64
  %c5     = add i32 %col, 80
  %c6     = add i32 %col, 96
  %c7     = add i32 %col, 112
  %lw_r0  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_w,  i32 0, i32 %col
  %lw_r1  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_w,  i32 0, i32 %c1
  %lw_r2  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_w,  i32 0, i32 %c2
  %lw_r3  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_w,  i32 0, i32 %c3
  %lw_r4  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_w,  i32 0, i32 %c4
  %lw_r5  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_w,  i32 0, i32 %c5
  %lw_r6  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_w,  i32 0, i32 %c6
  %lw_r7  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_w,  i32 0, i32 %c7
  %lq_r0  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_q,  i32 0, i32 %col
  %lq_r1  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_q,  i32 0, i32 %c1
  %lq_r2  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_q,  i32 0, i32 %c2
  %lq_r3  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_q,  i32 0, i32 %c3
  %lq_r4  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_q,  i32 0, i32 %c4
  %lq_r5  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_q,  i32 0, i32 %c5
  %lq_r6  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_q,  i32 0, i32 %c6
  %lq_r7  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_q,  i32 0, i32 %c7
  %lk_r0  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_kt, i32 0, i32 %col
  %lk_r1  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_kt, i32 0, i32 %c1
  %lk_r2  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_kt, i32 0, i32 %c2
  %lk_r3  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_kt, i32 0, i32 %c3
  %lk_r4  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_kt, i32 0, i32 %c4
  %lk_r5  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_kt, i32 0, i32 %c5
  %lk_r6  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_kt, i32 0, i32 %c6
  %lk_r7  = getelementptr inbounds [128 x <16 x half>], ptr addrspace(3) @lds_wyr_kt, i32 0, i32 %c7
  %la_r   = getelementptr inbounds [16 x <16 x half>],  ptr addrspace(3) @lds_wyr_a,  i32 0, i32 %col

  %vt256  = shl i64 %vt64, 8
  %l8_i   = shl i32 %lane, 3
  %l8_64  = zext i32 %l8_i to i64
  %u_loc  = add i64 %vt256, %l8_64
  %h128   = shl i64 %h64, 7
  %out_c  = add i64 %h128, %vi64
  br label %cloop

cloop:
  %c  = phi i32 [ 0, %entry ], [ %cn, %ccomp ]
  %s0 = phi <8 x float> [ %s0_i, %entry ], [ %s0_n, %ccomp ]
  %s1 = phi <8 x float> [ %s1_i, %entry ], [ %s1_n, %ccomp ]
  %s2 = phi <8 x float> [ %s2_i, %entry ], [ %s2_n, %ccomp ]
  %s3 = phi <8 x float> [ %s3_i, %entry ], [ %s3_n, %ccomp ]
  %s4 = phi <8 x float> [ %s4_i, %entry ], [ %s4_n, %ccomp ]
  %s5 = phi <8 x float> [ %s5_i, %entry ], [ %s5_n, %ccomp ]
  %s6 = phi <8 x float> [ %s6_i, %entry ], [ %s6_n, %ccomp ]
  %s7 = phi <8 x float> [ %s7_i, %entry ], [ %s7_n, %ccomp ]
  %cc = icmp ult i32 %c, %n_chk
  br i1 %cc, label %cbody, label %done

cbody:
  %c64   = zext i32 %c to i64
  %c32   = shl i64 %c64, 5
  %ch    = add i64 %c32, %h64
  %ch2k  = shl i64 %ch, 11
  %ch256 = shl i64 %ch, 8
  %g_off = add i64 %ch2k, %t16_64

  ; Cooperative 64-thread x 2-row load of wy_w, wy_q, wy_kt, wy_a into 12.5 KiB LDS!
  %pgw  = getelementptr inbounds half, ptr addrspace(1) %wy_w,  i64 %g_off
  %pgq  = getelementptr inbounds half, ptr addrspace(1) %wy_q,  i64 %g_off
  %pgk  = getelementptr inbounds half, ptr addrspace(1) %wy_kt, i64 %g_off
  %pgw1 = getelementptr inbounds half, ptr addrspace(1) %pgw,   i64 1024
  %pgq1 = getelementptr inbounds half, ptr addrspace(1) %pgq,   i64 1024
  %pgk1 = getelementptr inbounds half, ptr addrspace(1) %pgk,   i64 1024
  %gw   = load <16 x half>, ptr addrspace(1) %pgw,  align 16
  %gq   = load <16 x half>, ptr addrspace(1) %pgq,  align 16
  %gk   = load <16 x half>, ptr addrspace(1) %pgk,  align 16
  %gw1  = load <16 x half>, ptr addrspace(1) %pgw1, align 16
  %gq1  = load <16 x half>, ptr addrspace(1) %pgq1, align 16
  %gk1  = load <16 x half>, ptr addrspace(1) %pgk1, align 16
  store <16 x half> %gw,  ptr addrspace(3) %lw_wr,  align 32
  store <16 x half> %gq,  ptr addrspace(3) %lq_wr,  align 32
  store <16 x half> %gk,  ptr addrspace(3) %lk_wr,  align 32
  store <16 x half> %gw1, ptr addrspace(3) %lw_wr1, align 32
  store <16 x half> %gq1, ptr addrspace(3) %lq_wr1, align 32
  store <16 x half> %gk1, ptr addrspace(3) %lk_wr1, align 32
  br i1 %is_al, label %ld_a, label %ccomp

ld_a:
  %ao_g = add i64 %ch256, %t16_64
  %pga  = getelementptr inbounds half, ptr addrspace(1) %wy_a, i64 %ao_g
  %ga   = load <16 x half>, ptr addrspace(1) %pga, align 16
  store <16 x half> %ga, ptr addrspace(3) %la_wr, align 32
  br label %ccomp

ccomp:
  call void @wg_barrier()

  %bs0 = call <16 x half> @d8f_to_b16h(<8 x float> %s0, i32 %half)
  %fw0 = load <16 x half>, ptr addrspace(3) %lw_r0, align 32
  %fq0 = load <16 x half>, ptr addrspace(3) %lq_r0, align 32
  %ws0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fw0, <16 x half> %bs0, <8 x float> zeroinitializer)
  %qs0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fq0, <16 x half> %bs0, <8 x float> zeroinitializer)

  %bs1 = call <16 x half> @d8f_to_b16h(<8 x float> %s1, i32 %half)
  %fw1 = load <16 x half>, ptr addrspace(3) %lw_r1, align 32
  %fq1 = load <16 x half>, ptr addrspace(3) %lq_r1, align 32
  %ws1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fw1, <16 x half> %bs1, <8 x float> %ws0)
  %qs1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fq1, <16 x half> %bs1, <8 x float> %qs0)

  %bs2 = call <16 x half> @d8f_to_b16h(<8 x float> %s2, i32 %half)
  %fw2 = load <16 x half>, ptr addrspace(3) %lw_r2, align 32
  %fq2 = load <16 x half>, ptr addrspace(3) %lq_r2, align 32
  %ws2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fw2, <16 x half> %bs2, <8 x float> %ws1)
  %qs2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fq2, <16 x half> %bs2, <8 x float> %qs1)

  %bs3 = call <16 x half> @d8f_to_b16h(<8 x float> %s3, i32 %half)
  %fw3 = load <16 x half>, ptr addrspace(3) %lw_r3, align 32
  %fq3 = load <16 x half>, ptr addrspace(3) %lq_r3, align 32
  %ws3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fw3, <16 x half> %bs3, <8 x float> %ws2)
  %qs3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fq3, <16 x half> %bs3, <8 x float> %qs2)

  %bs4 = call <16 x half> @d8f_to_b16h(<8 x float> %s4, i32 %half)
  %fw4 = load <16 x half>, ptr addrspace(3) %lw_r4, align 32
  %fq4 = load <16 x half>, ptr addrspace(3) %lq_r4, align 32
  %ws4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fw4, <16 x half> %bs4, <8 x float> %ws3)
  %qs4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fq4, <16 x half> %bs4, <8 x float> %qs3)

  %bs5 = call <16 x half> @d8f_to_b16h(<8 x float> %s5, i32 %half)
  %fw5 = load <16 x half>, ptr addrspace(3) %lw_r5, align 32
  %fq5 = load <16 x half>, ptr addrspace(3) %lq_r5, align 32
  %ws5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fw5, <16 x half> %bs5, <8 x float> %ws4)
  %qs5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fq5, <16 x half> %bs5, <8 x float> %qs4)

  %bs6 = call <16 x half> @d8f_to_b16h(<8 x float> %s6, i32 %half)
  %fw6 = load <16 x half>, ptr addrspace(3) %lw_r6, align 32
  %fq6 = load <16 x half>, ptr addrspace(3) %lq_r6, align 32
  %ws6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fw6, <16 x half> %bs6, <8 x float> %ws5)
  %qs6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fq6, <16 x half> %bs6, <8 x float> %qs5)

  %bs7 = call <16 x half> @d8f_to_b16h(<8 x float> %s7, i32 %half)
  %fw7 = load <16 x half>, ptr addrspace(3) %lw_r7, align 32
  %fq7 = load <16 x half>, ptr addrspace(3) %lq_r7, align 32
  %ws7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fw7, <16 x half> %bs7, <8 x float> %ws6)
  %qs7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fq7, <16 x half> %bs7, <8 x float> %qs6)

  %uo    = add i64 %ch2k, %u_loc
  %pu    = getelementptr inbounds half, ptr addrspace(1) %wy_u, i64 %uo
  %uh    = load <8 x half>, ptr addrspace(1) %pu, align 16
  %uf    = fpext <8 x half> %uh to <8 x float>
  %unew  = fsub <8 x float> %uf, %ws7
  %bunew = call <16 x half> @d8f_to_b16h(<8 x float> %unew, i32 %half)

  %fa    = load <16 x half>, ptr addrspace(3) %la_r, align 32
  %out8  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fa, <16 x half> %bunew, <8 x float> %qs7)
  %cbase = shl i32 %c, 4
  call void @store_gdn_out8(<8 x float> %out8, ptr addrspace(1) %gdn_out, i32 %cbase, i32 %half, i32 %B, i64 %out_c)

  %pge   = getelementptr inbounds float, ptr addrspace(1) %wy_ge, i64 %ch
  %ge_f  = load float, ptr addrspace(1) %pge, align 4
  %ge0   = insertelement <8 x float> undef, float %ge_f, i32 0
  %ge8   = shufflevector <8 x float> %ge0, <8 x float> undef, <8 x i32> zeroinitializer

  %fk0 = load <16 x half>, ptr addrspace(3) %lk_r0, align 32
  %fk1 = load <16 x half>, ptr addrspace(3) %lk_r1, align 32
  %fk2 = load <16 x half>, ptr addrspace(3) %lk_r2, align 32
  %fk3 = load <16 x half>, ptr addrspace(3) %lk_r3, align 32
  %fk4 = load <16 x half>, ptr addrspace(3) %lk_r4, align 32
  %fk5 = load <16 x half>, ptr addrspace(3) %lk_r5, align 32
  %fk6 = load <16 x half>, ptr addrspace(3) %lk_r6, align 32
  %fk7 = load <16 x half>, ptr addrspace(3) %lk_r7, align 32

  %sd0 = fmul <8 x float> %s0, %ge8
  %sd1 = fmul <8 x float> %s1, %ge8
  %sd2 = fmul <8 x float> %s2, %ge8
  %sd3 = fmul <8 x float> %s3, %ge8
  %sd4 = fmul <8 x float> %s4, %ge8
  %sd5 = fmul <8 x float> %s5, %ge8
  %sd6 = fmul <8 x float> %s6, %ge8
  %sd7 = fmul <8 x float> %s7, %ge8

  %s0_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fk0, <16 x half> %bunew, <8 x float> %sd0)
  %s1_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fk1, <16 x half> %bunew, <8 x float> %sd1)
  %s2_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fk2, <16 x half> %bunew, <8 x float> %sd2)
  %s3_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fk3, <16 x half> %bunew, <8 x float> %sd3)
  %s4_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fk4, <16 x half> %bunew, <8 x float> %sd4)
  %s5_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fk5, <16 x half> %bunew, <8 x float> %sd5)
  %s6_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fk6, <16 x half> %bunew, <8 x float> %sd6)
  %s7_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fk7, <16 x half> %bunew, <8 x float> %sd7)

  call void @wg_barrier()
  %cn = add i32 %c, 1
  br label %cloop

done:
  call void @store_s_tile_bf16(<8 x float> %s0, ptr addrspace(1) %ssm_state_out, i64 %sv_base, i64 0,   i64 %half64)
  call void @store_s_tile_bf16(<8 x float> %s1, ptr addrspace(1) %ssm_state_out, i64 %sv_base, i64 16,  i64 %half64)
  call void @store_s_tile_bf16(<8 x float> %s2, ptr addrspace(1) %ssm_state_out, i64 %sv_base, i64 32,  i64 %half64)
  call void @store_s_tile_bf16(<8 x float> %s3, ptr addrspace(1) %ssm_state_out, i64 %sv_base, i64 48,  i64 %half64)
  call void @store_s_tile_bf16(<8 x float> %s4, ptr addrspace(1) %ssm_state_out, i64 %sv_base, i64 64,  i64 %half64)
  call void @store_s_tile_bf16(<8 x float> %s5, ptr addrspace(1) %ssm_state_out, i64 %sv_base, i64 80,  i64 %half64)
  call void @store_s_tile_bf16(<8 x float> %s6, ptr addrspace(1) %ssm_state_out, i64 %sv_base, i64 96,  i64 %half64)
  call void @store_s_tile_bf16(<8 x float> %s7, ptr addrspace(1) %ssm_state_out, i64 %sv_base, i64 112, i64 %half64)
  ret void
}

; Stage 10A-2: 100%-Parallel Width-4 Causal GDN Conv1D + SiLU (replaces 32 serial WGs with 4,096 WGs!)
; Grid: ((B + 15) / 16) * 32 * 256, WG: 256 (gid = blk * 32 + cg, ch = cg * 256 + tid)
; conv_state_in is strictly READ-ONLY -> 0 races across all blocks!
define amdgpu_kernel void @gdn_conv_chunk_par_w32(
    ptr addrspace(1) noalias readonly %qkv_in,      ; [B, 12288]
    ptr addrspace(1) noalias readonly %conv_state_in,; [8192, 3]
    ptr addrspace(1) noalias readonly %conv_w,      ; [8192, 4]
    ptr addrspace(1) noalias writeonly %qkv_out,    ; [B, 8192]
    i32 %B) #2 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %blk   = lshr i32 %gid, 5
  %cg    = and i32 %gid, 31
  %cg256 = shl i32 %cg, 8
  %ch    = add i32 %cg256, %tid
  %ch64  = zext i32 %ch to i64

  %b0    = shl i32 %blk, 4
  %b0_p16 = add i32 %b0, 16
  %lt_b  = icmp ult i32 %b0_p16, %B
  %b_end = select i1 %lt_b, i32 %b0_p16, i32 %B
  %has_w = icmp ult i32 %b0, %b_end
  br i1 %has_w, label %setup, label %exit

setup:
  %w_off = shl i64 %ch64, 2
  %pw    = getelementptr inbounds float, ptr addrspace(1) %conv_w, i64 %w_off
  %w4    = load <4 x float>, ptr addrspace(1) %pw, align 16
  %w0    = extractelement <4 x float> %w4, i32 0
  %w1    = extractelement <4 x float> %w4, i32 1
  %w2    = extractelement <4 x float> %w4, i32 2
  %w3    = extractelement <4 x float> %w4, i32 3

  %is_b0 = icmp eq i32 %b0, 0
  br i1 %is_b0, label %tap_st, label %tap_in

tap_st:
  %st_off = mul i64 %ch64, 3
  %ps0   = getelementptr inbounds float, ptr addrspace(1) %conv_state_in, i64 %st_off
  %ps1   = getelementptr inbounds float, ptr addrspace(1) %ps0, i64 1
  %ps2   = getelementptr inbounds float, ptr addrspace(1) %ps0, i64 2
  %sx0   = load float, ptr addrspace(1) %ps0, align 4
  %sx1   = load float, ptr addrspace(1) %ps1, align 4
  %sx2   = load float, ptr addrspace(1) %ps2, align 4
  br label %bloop

tap_in:
  ; b0 >= 16 >= 3, so b0-3, b0-2, b0-1 are ALWAYS valid indices in qkv_in!
  %bm3   = sub i32 %b0, 3
  %bm2   = sub i32 %b0, 2
  %bm1   = sub i32 %b0, 1
  %bm3_64 = zext i32 %bm3 to i64
  %bm2_64 = zext i32 %bm2 to i64
  %bm1_64 = zext i32 %bm1 to i64
  %o0a   = mul i64 %bm3_64, 12288
  %o0    = add i64 %o0a, %ch64
  %o1a   = mul i64 %bm2_64, 12288
  %o1    = add i64 %o1a, %ch64
  %o2a   = mul i64 %bm1_64, 12288
  %o2    = add i64 %o2a, %ch64
  %pi0   = getelementptr inbounds float, ptr addrspace(1) %qkv_in, i64 %o0
  %pi1   = getelementptr inbounds float, ptr addrspace(1) %qkv_in, i64 %o1
  %pi2   = getelementptr inbounds float, ptr addrspace(1) %qkv_in, i64 %o2
  %ix0   = load float, ptr addrspace(1) %pi0, align 4
  %ix1   = load float, ptr addrspace(1) %pi1, align 4
  %ix2   = load float, ptr addrspace(1) %pi2, align 4
  br label %bloop

bloop:
  %b   = phi i32   [ %b0,  %tap_st ], [ %b0,  %tap_in ], [ %bn, %bbody ]
  %x0  = phi float [ %sx0, %tap_st ], [ %ix0, %tap_in ], [ %x1, %bbody ]
  %x1  = phi float [ %sx1, %tap_st ], [ %ix1, %tap_in ], [ %x2, %bbody ]
  %x2  = phi float [ %sx2, %tap_st ], [ %ix2, %tap_in ], [ %x3, %bbody ]
  %cb  = icmp ult i32 %b, %b_end
  br i1 %cb, label %bbody, label %exit

bbody:
  %b64   = zext i32 %b to i64
  %bi12  = mul i64 %b64, 12288
  %ioff  = add i64 %bi12, %ch64
  %pi    = getelementptr inbounds float, ptr addrspace(1) %qkv_in, i64 %ioff
  %x3    = load float, ptr addrspace(1) %pi, align 4

  %a0    = fmul float %x0, %w0
  %a1    = call float @llvm.fma.f32(float %x1, float %w1, float %a0)
  %a2    = call float @llvm.fma.f32(float %x2, float %w2, float %a1)
  %a3    = call float @llvm.fma.f32(float %x3, float %w3, float %a2)
  %y     = call float @silu_f32(float %a3)

  %bo8   = shl i64 %b64, 13
  %ooff  = add i64 %bo8, %ch64
  %po    = getelementptr inbounds float, ptr addrspace(1) %qkv_out, i64 %ooff
  store float %y, ptr addrspace(1) %po, align 4
  %bn    = add i32 %b, 1
  br label %bloop

exit:
  ret void
}

; Tiny 32-WG post-conv state commit (ALL B >= 1): writes last 3 tokens (shifting conv_state_out if B < 3)!
; Grid: 8192, WG: 256
define amdgpu_kernel void @gdn_conv_save_w32(
    ptr addrspace(1) noalias readonly %qkv_in,
    ptr addrspace(1) noalias %conv_state_out,
    i32 %B) #2 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %g256  = shl i32 %gid, 8
  %ch    = add i32 %g256, %tid
  %ch64  = zext i32 %ch to i64

  %st_off = mul i64 %ch64, 3
  %po0   = getelementptr inbounds float, ptr addrspace(1) %conv_state_out, i64 %st_off
  %po1   = getelementptr inbounds float, ptr addrspace(1) %po0, i64 1
  %po2   = getelementptr inbounds float, ptr addrspace(1) %po0, i64 2

  %ge3   = icmp uge i32 %B, 3
  br i1 %ge3, label %fast_ge3, label %short_b

fast_ge3:
  %bm3   = sub i32 %B, 3
  %bm2   = sub i32 %B, 2
  %bm1   = sub i32 %B, 1
  %bm3_64 = zext i32 %bm3 to i64
  %bm2_64 = zext i32 %bm2 to i64
  %bm1_64 = zext i32 %bm1 to i64
  %o0a   = mul i64 %bm3_64, 12288
  %o0    = add i64 %o0a, %ch64
  %o1a   = mul i64 %bm2_64, 12288
  %o1    = add i64 %o1a, %ch64
  %o2a   = mul i64 %bm1_64, 12288
  %o2    = add i64 %o2a, %ch64
  %pi0   = getelementptr inbounds float, ptr addrspace(1) %qkv_in, i64 %o0
  %pi1   = getelementptr inbounds float, ptr addrspace(1) %qkv_in, i64 %o1
  %pi2   = getelementptr inbounds float, ptr addrspace(1) %qkv_in, i64 %o2
  %v0    = load float, ptr addrspace(1) %pi0, align 4
  %v1    = load float, ptr addrspace(1) %pi1, align 4
  %v2    = load float, ptr addrspace(1) %pi2, align 4
  br label %commit

short_b:
  %is_b2 = icmp eq i32 %B, 2
  br i1 %is_b2, label %b_eq2, label %b_lt2

b_eq2:
  %s2_2  = load float, ptr addrspace(1) %po2, align 4
  %pq0_2 = getelementptr inbounds float, ptr addrspace(1) %qkv_in, i64 %ch64
  %o1_2  = add i64 %ch64, 12288
  %pq1_2 = getelementptr inbounds float, ptr addrspace(1) %qkv_in, i64 %o1_2
  %q0_2  = load float, ptr addrspace(1) %pq0_2, align 4
  %q1_2  = load float, ptr addrspace(1) %pq1_2, align 4
  br label %commit

b_lt2:
  %is_b1 = icmp eq i32 %B, 1
  br i1 %is_b1, label %b_eq1, label %exit

b_eq1:
  %s1_1  = load float, ptr addrspace(1) %po1, align 4
  %s2_1  = load float, ptr addrspace(1) %po2, align 4
  %pq0_1 = getelementptr inbounds float, ptr addrspace(1) %qkv_in, i64 %ch64
  %q0_1  = load float, ptr addrspace(1) %pq0_1, align 4
  br label %commit

commit:
  %out0  = phi float [ %v0, %fast_ge3 ], [ %s2_2, %b_eq2 ], [ %s1_1, %b_eq1 ]
  %out1  = phi float [ %v1, %fast_ge3 ], [ %q0_2, %b_eq2 ], [ %s2_1, %b_eq1 ]
  %out2  = phi float [ %v2, %fast_ge3 ], [ %q1_2, %b_eq2 ], [ %q0_1, %b_eq1 ]
  store float %out0, ptr addrspace(1) %po0, align 4
  store float %out1, ptr addrspace(1) %po1, align 4
  store float %out2, ptr addrspace(1) %po2, align 4
  br label %exit

exit:
  ret void
}

; (moe_fwht_swiglu_fwht_q8_128_w32 merged into moe_fwht_swiglu_fwht_q8_w32 via m128=1)

define internal <8 x float> @moe_wmma128_scale_acc(
    <8 x float> %fin, <8 x i32> %iacc, float %wd,
    ptr addrspace(1) %x_sc128, i64 %blk64, i64 %nblk64,
    i32 %xr0, i32 %xr1, i32 %xr2, i32 %xr3, i32 %xr4, i32 %xr5, i32 %xr6, i32 %xr7) alwaysinline {
entry:
  %df  = sitofp <8 x i32> %iacc to <8 x float>
  %r0 = zext i32 %xr0 to i64
  %o0 = mul i64 %r0, %nblk64
  %i0 = add i64 %o0, %blk64
  %p0 = getelementptr inbounds float, ptr addrspace(1) %x_sc128, i64 %i0
  %s0 = load float, ptr addrspace(1) %p0, align 4

  %r1 = zext i32 %xr1 to i64
  %o1 = mul i64 %r1, %nblk64
  %i1 = add i64 %o1, %blk64
  %p1 = getelementptr inbounds float, ptr addrspace(1) %x_sc128, i64 %i1
  %s1 = load float, ptr addrspace(1) %p1, align 4

  %r2 = zext i32 %xr2 to i64
  %o2 = mul i64 %r2, %nblk64
  %i2 = add i64 %o2, %blk64
  %p2 = getelementptr inbounds float, ptr addrspace(1) %x_sc128, i64 %i2
  %s2 = load float, ptr addrspace(1) %p2, align 4

  %r3 = zext i32 %xr3 to i64
  %o3 = mul i64 %r3, %nblk64
  %i3 = add i64 %o3, %blk64
  %p3 = getelementptr inbounds float, ptr addrspace(1) %x_sc128, i64 %i3
  %s3 = load float, ptr addrspace(1) %p3, align 4

  %r4 = zext i32 %xr4 to i64
  %o4 = mul i64 %r4, %nblk64
  %i4 = add i64 %o4, %blk64
  %p4 = getelementptr inbounds float, ptr addrspace(1) %x_sc128, i64 %i4
  %s4 = load float, ptr addrspace(1) %p4, align 4

  %r5 = zext i32 %xr5 to i64
  %o5 = mul i64 %r5, %nblk64
  %i5 = add i64 %o5, %blk64
  %p5 = getelementptr inbounds float, ptr addrspace(1) %x_sc128, i64 %i5
  %s5 = load float, ptr addrspace(1) %p5, align 4

  %r6 = zext i32 %xr6 to i64
  %o6 = mul i64 %r6, %nblk64
  %i6 = add i64 %o6, %blk64
  %p6 = getelementptr inbounds float, ptr addrspace(1) %x_sc128, i64 %i6
  %s6 = load float, ptr addrspace(1) %p6, align 4

  %r7 = zext i32 %xr7 to i64
  %o7 = mul i64 %r7, %nblk64
  %i7 = add i64 %o7, %blk64
  %p7 = getelementptr inbounds float, ptr addrspace(1) %x_sc128, i64 %i7
  %s7 = load float, ptr addrspace(1) %p7, align 4

  %v0 = insertelement <8 x float> undef, float %s0, i32 0
  %v1 = insertelement <8 x float> %v0,   float %s1, i32 1
  %v2 = insertelement <8 x float> %v1,   float %s2, i32 2
  %v3 = insertelement <8 x float> %v2,   float %s3, i32 3
  %v4 = insertelement <8 x float> %v3,   float %s4, i32 4
  %v5 = insertelement <8 x float> %v4,   float %s5, i32 5
  %v6 = insertelement <8 x float> %v5,   float %s6, i32 6
  %v7 = insertelement <8 x float> %v6,   float %s7, i32 7
  %w0 = insertelement <8 x float> undef, float %wd, i32 0
  %w8 = shufflevector <8 x float> %w0, <8 x float> undef, <8 x i32> zeroinitializer
  %sc = fmul <8 x float> %w8, %v7
  %pr = fmul <8 x float> %df, %sc
  %rs = fadd <8 x float> %fin, %pr
  ret <8 x float> %rs
}

@lds_moe_xr = internal addrspace(3) global [64 x i32] undef, align 16

define internal <8 x float> @moe_wmma128_scale_acc_lds(
    <8 x float> %fin, <8 x i32> %iv, float %wd,
    ptr addrspace(1) %x_sc128, i64 %blk64, i64 %nblk64, i32 %lds_h) alwaysinline {
  %l0 = getelementptr inbounds [64 x i32], ptr addrspace(3) @lds_moe_xr, i32 0, i32 %lds_h
  %l1 = getelementptr inbounds i32, ptr addrspace(3) %l0, i32 2
  %l2 = getelementptr inbounds i32, ptr addrspace(3) %l0, i32 4
  %l3 = getelementptr inbounds i32, ptr addrspace(3) %l0, i32 6
  %l4 = getelementptr inbounds i32, ptr addrspace(3) %l0, i32 8
  %l5 = getelementptr inbounds i32, ptr addrspace(3) %l0, i32 10
  %l6 = getelementptr inbounds i32, ptr addrspace(3) %l0, i32 12
  %l7 = getelementptr inbounds i32, ptr addrspace(3) %l0, i32 14
  %xr0 = load i32, ptr addrspace(3) %l0, align 4
  %xr1 = load i32, ptr addrspace(3) %l1, align 4
  %xr2 = load i32, ptr addrspace(3) %l2, align 4
  %xr3 = load i32, ptr addrspace(3) %l3, align 4
  %xr4 = load i32, ptr addrspace(3) %l4, align 4
  %xr5 = load i32, ptr addrspace(3) %l5, align 4
  %xr6 = load i32, ptr addrspace(3) %l6, align 4
  %xr7 = load i32, ptr addrspace(3) %l7, align 4
  %rs  = call <8 x float> @moe_wmma128_scale_acc(<8 x float> %fin, <8 x i32> %iv, float %wd, ptr addrspace(1) %x_sc128, i64 %blk64, i64 %nblk64, i32 %xr0, i32 %xr1, i32 %xr2, i32 %xr3, i32 %xr4, i32 %xr5, i32 %xr6, i32 %xr7)
  ret <8 x float> %rs
}

; Double-buffered XOR-swizzled 128M x 64N x K=64 INT8 LDS = 26,624 B -> 2 WGs/WGP (16 waves/WGP), ONLY 2 barriers/K=128, 100% coalesced 4-lane loads!
@ml_w  = internal addrspace(3) global [2 x [64  x [4 x <4 x i32>]]] undef, align 16
@ml_x  = internal addrspace(3) global [2 x [128 x [4 x <4 x i32>]]] undef, align 16
@ml_ws = internal addrspace(3) global [2 x [64  x float]] undef, align 16
@ml_xs = internal addrspace(3) global [2 x [128 x float]] undef, align 16
@ml_ep = internal addrspace(3) global [128 x i32] undef, align 16

%iacc4_t = type { <8 x i32>, <8 x i32>, <8 x i32>, <8 x i32> }

define internal fastcc void @ml_wg_bar() alwaysinline {
  call void @llvm.amdgcn.sched.barrier(i32 0)
  call void asm sideeffect "s_waitcnt lgkmcnt(0)\0As_barrier", "~{memory}"()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  ret void
}

define internal fastcc void @st_w_lo1(<4 x i32> %r0, i32 %row0, i32 %s0) alwaysinline {
  %u0 = call <4 x i32> @i4_lo_to_i8(<4 x i32> %r0)
  %p0 = getelementptr inbounds [2 x [64 x [4 x <4 x i32>]]], ptr addrspace(3) @ml_w, i32 0, i32 0, i32 %row0, i32 %s0
  store <4 x i32> %u0, ptr addrspace(3) %p0, align 16
  ret void
}

define internal fastcc void @st_w_hi1(<4 x i32> %r0, i32 %row0, i32 %s0) alwaysinline {
  %u0 = call <4 x i32> @i4_hi_to_i8(<4 x i32> %r0)
  %p0 = getelementptr inbounds [2 x [64 x [4 x <4 x i32>]]], ptr addrspace(3) @ml_w, i32 0, i32 1, i32 %row0, i32 %s0
  store <4 x i32> %u0, ptr addrspace(3) %p0, align 16
  ret void
}

; 16 back-to-back INT8 WMMAs across K=64 with double-buffered LDS->VGPR prefetch (0 lgkmcnt stalls, <=192 VGPRs!)
define internal fastcc %iacc4_t @wmma_k64(
    i32 %buf, i32 %xa_r, i32 %xb_r, i32 %w0_r, i32 %w1_r,
    i32 %s0, i32 %s1, i32 %s2, i32 %s3, %iacc4_t %in) alwaysinline {
  %m00 = extractvalue %iacc4_t %in, 0
  %m10 = extractvalue %iacc4_t %in, 1
  %m01 = extractvalue %iacc4_t %in, 2
  %m11 = extractvalue %iacc4_t %in, 3

  ; Slice 0 loads + Slice 1 prefetch -> 4 WMMAs (Slice 1 arrives with 0 stall!)
  %pxa0 = getelementptr inbounds [2 x [128 x [4 x <4 x i32>]]], ptr addrspace(3) @ml_x, i32 0, i32 %buf, i32 %xa_r, i32 %s0
  %pxb0 = getelementptr inbounds [2 x [128 x [4 x <4 x i32>]]], ptr addrspace(3) @ml_x, i32 0, i32 %buf, i32 %xb_r, i32 %s0
  %pw00 = getelementptr inbounds [2 x [64  x [4 x <4 x i32>]]], ptr addrspace(3) @ml_w, i32 0, i32 %buf, i32 %w0_r, i32 %s0
  %pw10 = getelementptr inbounds [2 x [64  x [4 x <4 x i32>]]], ptr addrspace(3) @ml_w, i32 0, i32 %buf, i32 %w1_r, i32 %s0
  %xa0  = load <4 x i32>, ptr addrspace(3) %pxa0, align 16
  %xb0  = load <4 x i32>, ptr addrspace(3) %pxb0, align 16
  %w00  = load <4 x i32>, ptr addrspace(3) %pw00, align 16
  %w10  = load <4 x i32>, ptr addrspace(3) %pw10, align 16
  %pxa1 = getelementptr inbounds [2 x [128 x [4 x <4 x i32>]]], ptr addrspace(3) @ml_x, i32 0, i32 %buf, i32 %xa_r, i32 %s1
  %pxb1 = getelementptr inbounds [2 x [128 x [4 x <4 x i32>]]], ptr addrspace(3) @ml_x, i32 0, i32 %buf, i32 %xb_r, i32 %s1
  %pw01 = getelementptr inbounds [2 x [64  x [4 x <4 x i32>]]], ptr addrspace(3) @ml_w, i32 0, i32 %buf, i32 %w0_r, i32 %s1
  %pw11 = getelementptr inbounds [2 x [64  x [4 x <4 x i32>]]], ptr addrspace(3) @ml_w, i32 0, i32 %buf, i32 %w1_r, i32 %s1
  %xa1  = load <4 x i32>, ptr addrspace(3) %pxa1, align 16
  %xb1  = load <4 x i32>, ptr addrspace(3) %pxb1, align 16
  %w01  = load <4 x i32>, ptr addrspace(3) %pw01, align 16
  %w11  = load <4 x i32>, ptr addrspace(3) %pw11, align 16
  %a00  = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0, i1 true, <4 x i32> %w00, <8 x i32> %m00, i1 false)
  %a10  = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xb0, i1 true, <4 x i32> %w00, <8 x i32> %m10, i1 false)
  %a01  = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0, i1 true, <4 x i32> %w10, <8 x i32> %m01, i1 false)
  %a11  = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xb0, i1 true, <4 x i32> %w10, <8 x i32> %m11, i1 false)
  call void @llvm.amdgcn.sched.barrier(i32 0)

  ; Slice 2 prefetch + Slice 1 WMMAs -> Slice 2 arrives with 0 stall!
  %pxa2 = getelementptr inbounds [2 x [128 x [4 x <4 x i32>]]], ptr addrspace(3) @ml_x, i32 0, i32 %buf, i32 %xa_r, i32 %s2
  %pxb2 = getelementptr inbounds [2 x [128 x [4 x <4 x i32>]]], ptr addrspace(3) @ml_x, i32 0, i32 %buf, i32 %xb_r, i32 %s2
  %pw02 = getelementptr inbounds [2 x [64  x [4 x <4 x i32>]]], ptr addrspace(3) @ml_w, i32 0, i32 %buf, i32 %w0_r, i32 %s2
  %pw12 = getelementptr inbounds [2 x [64  x [4 x <4 x i32>]]], ptr addrspace(3) @ml_w, i32 0, i32 %buf, i32 %w1_r, i32 %s2
  %xa2  = load <4 x i32>, ptr addrspace(3) %pxa2, align 16
  %xb2  = load <4 x i32>, ptr addrspace(3) %pxb2, align 16
  %w02  = load <4 x i32>, ptr addrspace(3) %pw02, align 16
  %w12  = load <4 x i32>, ptr addrspace(3) %pw12, align 16
  %b00  = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1, i1 true, <4 x i32> %w01, <8 x i32> %a00, i1 false)
  %b10  = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xb1, i1 true, <4 x i32> %w01, <8 x i32> %a10, i1 false)
  %b01  = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1, i1 true, <4 x i32> %w11, <8 x i32> %a01, i1 false)
  %b11  = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xb1, i1 true, <4 x i32> %w11, <8 x i32> %a11, i1 false)
  call void @llvm.amdgcn.sched.barrier(i32 0)

  ; Slice 3 prefetch + Slice 2 WMMAs -> Slice 3 arrives with 0 stall!
  %pxa3 = getelementptr inbounds [2 x [128 x [4 x <4 x i32>]]], ptr addrspace(3) @ml_x, i32 0, i32 %buf, i32 %xa_r, i32 %s3
  %pxb3 = getelementptr inbounds [2 x [128 x [4 x <4 x i32>]]], ptr addrspace(3) @ml_x, i32 0, i32 %buf, i32 %xb_r, i32 %s3
  %pw03 = getelementptr inbounds [2 x [64  x [4 x <4 x i32>]]], ptr addrspace(3) @ml_w, i32 0, i32 %buf, i32 %w0_r, i32 %s3
  %pw13 = getelementptr inbounds [2 x [64  x [4 x <4 x i32>]]], ptr addrspace(3) @ml_w, i32 0, i32 %buf, i32 %w1_r, i32 %s3
  %xa3  = load <4 x i32>, ptr addrspace(3) %pxa3, align 16
  %xb3  = load <4 x i32>, ptr addrspace(3) %pxb3, align 16
  %w03  = load <4 x i32>, ptr addrspace(3) %pw03, align 16
  %w13  = load <4 x i32>, ptr addrspace(3) %pw13, align 16
  %c00  = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa2, i1 true, <4 x i32> %w02, <8 x i32> %b00, i1 false)
  %c10  = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xb2, i1 true, <4 x i32> %w02, <8 x i32> %b10, i1 false)
  %c01  = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa2, i1 true, <4 x i32> %w12, <8 x i32> %b01, i1 false)
  %c11  = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xb2, i1 true, <4 x i32> %w12, <8 x i32> %b11, i1 false)
  call void @llvm.amdgcn.sched.barrier(i32 0)

  ; Slice 3 WMMAs
  %d00  = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa3, i1 true, <4 x i32> %w03, <8 x i32> %c00, i1 false)
  %d10  = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xb3, i1 true, <4 x i32> %w03, <8 x i32> %c10, i1 false)
  %d01  = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa3, i1 true, <4 x i32> %w13, <8 x i32> %c01, i1 false)
  %d11  = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xb3, i1 true, <4 x i32> %w13, <8 x i32> %c11, i1 false)
  %o0   = insertvalue %iacc4_t undef, <8 x i32> %d00, 0
  %o1   = insertvalue %iacc4_t %o0,   <8 x i32> %d10, 1
  %o2   = insertvalue %iacc4_t %o1,   <8 x i32> %d01, 2
  %o3   = insertvalue %iacc4_t %o2,   <8 x i32> %d11, 3
  ret %iacc4_t %o3
}

define internal fastcc <8 x float> @ld_xsc8(i32 %slot, i32 %base) alwaysinline {
  %p0 = getelementptr inbounds [2 x [128 x float]], ptr addrspace(3) @ml_xs, i32 0, i32 %slot, i32 %base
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
  %v0 = insertelement <8 x float> undef, float %s0, i32 0
  %v1 = insertelement <8 x float> %v0,   float %s1, i32 1
  %v2 = insertelement <8 x float> %v1,   float %s2, i32 2
  %v3 = insertelement <8 x float> %v2,   float %s3, i32 3
  %v4 = insertelement <8 x float> %v3,   float %s4, i32 4
  %v5 = insertelement <8 x float> %v4,   float %s5, i32 5
  %v6 = insertelement <8 x float> %v5,   float %s6, i32 6
  %v7 = insertelement <8 x float> %v6,   float %s7, i32 7
  ret <8 x float> %v7
}

define internal fastcc <8 x float> @scale_acc(<8 x float> %fin, <8 x i32> %iv, float %wd, <8 x float> %xsc8) alwaysinline {
  %df  = sitofp <8 x i32> %iv to <8 x float>
  %w0  = insertelement <8 x float> undef, float %wd, i32 0
  %w8  = shufflevector <8 x float> %w0, <8 x float> undef, <8 x i32> zeroinitializer
  %sc8 = fmul <8 x float> %w8, %xsc8
  %res = call <8 x float> @llvm.fma.v8f32(<8 x float> %df, <8 x float> %sc8, <8 x float> %fin)
  ret <8 x float> %res
}

define internal fastcc void @st1_ep(
    float %v, ptr addrspace(1) %y,
    i32 %mr, i32 %cnt, i64 %nr64, i64 %N64, i1 %as_bf16) alwaysinline {
entry:
  %ok = icmp ult i32 %mr, %cnt
  br i1 %ok, label %do, label %ret
do:
  %ppr  = getelementptr inbounds [128 x i32], ptr addrspace(3) @ml_ep, i32 0, i32 %mr
  %pr   = load i32, ptr addrspace(3) %ppr, align 4
  %prz  = zext i32 %pr to i64
  %ym   = mul nuw i64 %prz, %N64
  %yo   = add nuw i64 %ym, %nr64
  br i1 %as_bf16, label %bf, label %f32
bf:
  %vi   = bitcast float %v to i32
  %vl   = lshr i32 %vi, 16
  %vr   = and i32 %vl, 1
  %va0  = add i32 %vi, 32767
  %va1  = add i32 %va0, %vr
  %vh32 = lshr i32 %va1, 16
  %vh16 = trunc i32 %vh32 to i16
  %pyb  = getelementptr inbounds i16, ptr addrspace(1) %y, i64 %yo
  store i16 %vh16, ptr addrspace(1) %pyb, align 2
  br label %ret
f32:
  %py   = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yo
  store float %v, ptr addrspace(1) %py, align 4
  br label %ret
ret:
  ret void
}

; Grid: (max_u * (fused_gu ? N_out/32 : N_out/64)) * 256, WG: 256
define amdgpu_kernel void @gemm_jko_i4r128_exps_wmma128_w32(
    ptr addrspace(1) noalias readonly %w_nibbles,
    ptr addrspace(1) noalias readonly %w_scales,
    ptr addrspace(1) noalias readonly %uniq_eids,
    ptr addrspace(1) noalias readonly %uniq_cnts,
    ptr addrspace(1) noalias readonly %eid_pairs,
    ptr addrspace(1) noalias readonly %n_uniq_ptr,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc128,
    ptr addrspace(1) noalias writeonly %y_batch,
    ptr addrspace(1) noalias readonly %w_nibbles_up,
    ptr addrspace(1) noalias readonly %w_scales_up,
    ptr addrspace(1) noalias writeonly %y_up,
    i32 %N_out, i32 %K, i32 %is_down) #8 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %col   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4

  %fused_gu = icmp ne ptr addrspace(1) %y_up, null
  %nwgs_gu  = lshr i32 %N_out, 5     ; N_out / 32 (32 Gate + 32 Up = 64 N-rows x 128 M!)
  %nwgs_1   = lshr i32 %N_out, 6     ; N_out / 64
  %n_wgs    = select i1 %fused_gu, i32 %nwgs_gu, i32 %nwgs_1
  %u        = udiv i32 %gid, %n_wgs
  %n_wg     = urem i32 %gid, %n_wgs
  %n_u      = load i32, ptr addrspace(1) %n_uniq_ptr, align 4
  %ok_u     = icmp ult i32 %u, %n_u
  br i1 %ok_u, label %setup, label %exit

setup:
  %u64    = zext i32 %u to i64
  %peid   = getelementptr inbounds i32, ptr addrspace(1) %uniq_eids, i64 %u64
  %pcnt   = getelementptr inbounds i32, ptr addrspace(1) %uniq_cnts, i64 %u64
  %raw_e  = load i32, ptr addrspace(1) %peid, align 4
  %eid    = and i32 %raw_e, 255
  %t_off  = lshr i32 %raw_e, 8
  %cnt    = load i32, ptr addrspace(1) %pcnt, align 4

  %nblk   = lshr i32 %K, 7
  %nblk64 = zext i32 %nblk to i64
  %K64    = zext i32 %K to i64
  %N64    = zext i32 %N_out to i64
  %eid64  = zext i32 %eid to i64
  %toff64 = zext i32 %t_off to i64
  %down_b = and i32 %is_down, 1
  %down_f = icmp ne i32 %down_b, 0
  %out_bf = icmp ne i32 %is_down, 0

  %ep_o0  = shl nuw i64 %eid64, 13
  %ep_off = add nuw i64 %ep_o0, %toff64
  %ep_ptr = getelementptr inbounds i32, ptr addrspace(1) %eid_pairs, i64 %ep_off

  ; ALL 256 threads = 64 coalesced 4-lane groups (100% 64B cache-line coalesced W & X loads, 0% divergence!)
  %g4     = lshr i32 %tid, 2         ; 0..63 (W row = g4; X rows = g4 & g4+64!)
  %c4     = and i32 %tid, 3          ; 0..3 (16B chunk 0, 16, 32, 48 of 64B line)
  %is_c0  = icmp eq i32 %c4, 0
  %c4_16  = shl nuw i32 %c4, 4
  %c4_64  = zext i32 %c4_16 to i64
  %g4_sw  = and i32 %g4, 3
  %sw_c   = xor i32 %c4, %g4_sw      ; IDENTICAL bank-free XOR swizzle for W[g4] and X[g4], X[g4+64]!

  ; Weight pointer (1 row per 4-lane group!)
  %w_hi32  = icmp uge i32 %g4, 32
  %w_is_up = and i1 %fused_gu, %w_hi32
  %wn_base = select i1 %w_is_up, ptr addrspace(1) %w_nibbles_up, ptr addrspace(1) %w_nibbles
  %ws_base = select i1 %w_is_up, ptr addrspace(1) %w_scales_up,  ptr addrspace(1) %w_scales
  %nwg32   = shl nuw i32 %n_wg, 5
  %nwg64   = shl nuw i32 %n_wg, 6
  %wr_m32  = and i32 %g4, 31
  %wr_gu   = add nuw i32 %nwg32, %wr_m32
  %wr_1    = add nuw i32 %nwg64, %g4
  %w_row   = select i1 %fused_gu, i32 %wr_gu, i32 %wr_1
  %wr64    = zext i32 %w_row to i64
  %er      = mul nuw i64 %eid64, %N64
  %row_g   = add nuw i64 %er, %wr64
  %blk_g   = mul nuw i64 %row_g, %nblk64
  %nib_g0  = shl nuw i64 %blk_g, 6
  %nib_g   = add nuw i64 %nib_g0, %c4_64
  %wn_row  = getelementptr inbounds i8, ptr addrspace(1) %wn_base, i64 %nib_g
  %ws_row  = getelementptr inbounds half, ptr addrspace(1) %ws_base, i64 %blk_g

  ; X rows (2 rows per 4-lane group: xr0 = g4 in 0..63, xr1 = g4+64 in 64..127)
  %xr0    = add nuw i32 %g4, 0
  %xr1    = or i32 %g4, 64
  %ok0    = icmp ult i32 %xr0, %cnt
  %ok1    = icmp ult i32 %xr1, %cnt

  ; Wave tile mapping: 8 waves = 4 M-waves (wave>>1) x 2 N-waves (wave&1) -> 32M x 32N per wave!
  %wave_m = lshr i32 %wave, 1
  %wave_n = and i32 %wave, 1
  %m_base = shl nuw i32 %wave_m, 5
  %wave_act = icmp ult i32 %m_base, %cnt
  %n_base_l = shl nuw i32 %wave_n, 5
  %xa_r   = add nuw i32 %m_base, %col
  %xb_r   = add nuw i32 %xa_r, 16
  %w0_r   = add nuw i32 %n_base_l, %col
  %w1_r   = add nuw i32 %w0_r, 16
  %c_sw   = and i32 %col, 3
  %cs0    = xor i32 0, %c_sw
  %cs1    = xor i32 1, %c_sw
  %cs2    = xor i32 2, %c_sw
  %cs3    = xor i32 3, %c_sw
  %xsh_a  = add nuw i32 %m_base, %half
  %xsh_b  = add nuw i32 %xsh_a, 16

  ; Output pointer & global N row for this wave
  %wn_is1 = icmp ne i32 %wave_n, 0
  %wv_up  = and i1 %fused_gu, %wn_is1
  %y_sel  = select i1 %wv_up, ptr addrspace(1) %y_up, ptr addrspace(1) %y_batch
  %ng_10  = add nuw i32 %nwg64, %n_base_l
  %ng_b   = select i1 %fused_gu, i32 %nwg32, i32 %ng_10
  %ng_0   = add nuw i32 %ng_b, %col
  %ng_1   = add nuw i32 %ng_0, 16
  %ng0_64 = zext i32 %ng_0 to i64
  %ng1_64 = zext i32 %ng_1 to i64

  ; --- PROLOGUE (b = 0): Load W[0] + X_lo[0] + cache ep_ptr into @ml_ep! ---
  %prw0  = load <4 x i32>, ptr addrspace(1) %wn_row, align 16
  call fastcc void @st_w_lo1(<4 x i32> %prw0, i32 %g4, i32 %sw_c)
  br i1 %is_c0, label %pro_ws, label %pro_x0
pro_ws:
  %pwdh  = load half, ptr addrspace(1) %ws_row, align 2
  %pwdf  = fpext half %pwdh to float
  %pws_p = getelementptr inbounds [2 x [64 x float]], ptr addrspace(3) @ml_ws, i32 0, i32 0, i32 %g4
  store float %pwdf, ptr addrspace(3) %pws_p, align 4
  br label %pro_x0

pro_x0:
  br i1 %ok0, label %pro_x0_do, label %pro_x0_z
pro_x0_z:
  br i1 %is_c0, label %pro_x0_zs, label %pro_x1
pro_x0_zs:
  %pxz00 = getelementptr inbounds [2 x [128 x float]], ptr addrspace(3) @ml_xs, i32 0, i32 0, i32 %xr0
  %pxz01 = getelementptr inbounds [2 x [128 x float]], ptr addrspace(3) @ml_xs, i32 0, i32 1, i32 %xr0
  store float 0.0, ptr addrspace(3) %pxz00, align 4
  store float 0.0, ptr addrspace(3) %pxz01, align 4
  br label %pro_x1
pro_x0_do:
  %xr0_64 = zext i32 %xr0 to i64
  %pep0   = getelementptr inbounds i32, ptr addrspace(1) %ep_ptr, i64 %xr0_64
  %prcv0  = load i32, ptr addrspace(1) %pep0, align 4
  %prcb0  = lshr i32 %prcv0, 3
  %xriv0  = select i1 %down_f, i32 %prcv0, i32 %prcb0
  %xri0_64 = zext i32 %xriv0 to i64
  %x_ro00 = mul nuw i64 %xri0_64, %K64
  %x_ro0  = add nuw i64 %x_ro00, %c4_64
  %x_rp0_p = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x_ro0
  %xs_ro0 = mul nuw i64 %xri0_64, %nblk64
  %xs_rp0_p = getelementptr inbounds float, ptr addrspace(1) %x_sc128, i64 %xs_ro0
  %px0_v  = load <4 x i32>, ptr addrspace(1) %x_rp0_p, align 16
  %plx0_0 = getelementptr inbounds [2 x [128 x [4 x <4 x i32>]]], ptr addrspace(3) @ml_x, i32 0, i32 0, i32 %xr0, i32 %sw_c
  store <4 x i32> %px0_v, ptr addrspace(3) %plx0_0, align 16
  br i1 %is_c0, label %pro_x0_sc, label %pro_x1
pro_x0_sc:
  %pxsv0  = load float, ptr addrspace(1) %xs_rp0_p, align 4
  %pxsp0  = getelementptr inbounds [2 x [128 x float]], ptr addrspace(3) @ml_xs, i32 0, i32 0, i32 %xr0
  store float %pxsv0, ptr addrspace(3) %pxsp0, align 4
  %plep0  = getelementptr inbounds [128 x i32], ptr addrspace(3) @ml_ep, i32 0, i32 %xr0
  store i32 %prcv0, ptr addrspace(3) %plep0, align 4
  br label %pro_x1

pro_x1:
  %x_rp0  = phi ptr addrspace(1) [ undef, %pro_x0_z ], [ undef, %pro_x0_zs ], [ %x_rp0_p, %pro_x0_do ], [ %x_rp0_p, %pro_x0_sc ]
  %xs_rp0 = phi ptr addrspace(1) [ undef, %pro_x0_z ], [ undef, %pro_x0_zs ], [ %xs_rp0_p, %pro_x0_do ], [ %xs_rp0_p, %pro_x0_sc ]
  br i1 %ok1, label %pro_x1_do, label %pro_x1_z
pro_x1_z:
  br i1 %is_c0, label %pro_x1_zs, label %pro_sync
pro_x1_zs:
  %pxz10 = getelementptr inbounds [2 x [128 x float]], ptr addrspace(3) @ml_xs, i32 0, i32 0, i32 %xr1
  %pxz11 = getelementptr inbounds [2 x [128 x float]], ptr addrspace(3) @ml_xs, i32 0, i32 1, i32 %xr1
  store float 0.0, ptr addrspace(3) %pxz10, align 4
  store float 0.0, ptr addrspace(3) %pxz11, align 4
  br label %pro_sync
pro_x1_do:
  %xr1_64 = zext i32 %xr1 to i64
  %pep1   = getelementptr inbounds i32, ptr addrspace(1) %ep_ptr, i64 %xr1_64
  %prcv1  = load i32, ptr addrspace(1) %pep1, align 4
  %prcb1  = lshr i32 %prcv1, 3
  %xriv1  = select i1 %down_f, i32 %prcv1, i32 %prcb1
  %xri1_64 = zext i32 %xriv1 to i64
  %x_ro10 = mul nuw i64 %xri1_64, %K64
  %x_ro1  = add nuw i64 %x_ro10, %c4_64
  %x_rp1_p = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x_ro1
  %xs_ro1 = mul nuw i64 %xri1_64, %nblk64
  %xs_rp1_p = getelementptr inbounds float, ptr addrspace(1) %x_sc128, i64 %xs_ro1
  %px1_v  = load <4 x i32>, ptr addrspace(1) %x_rp1_p, align 16
  %plx1_0 = getelementptr inbounds [2 x [128 x [4 x <4 x i32>]]], ptr addrspace(3) @ml_x, i32 0, i32 0, i32 %xr1, i32 %sw_c
  store <4 x i32> %px1_v, ptr addrspace(3) %plx1_0, align 16
  br i1 %is_c0, label %pro_x1_sc, label %pro_sync
pro_x1_sc:
  %pxsv1  = load float, ptr addrspace(1) %xs_rp1_p, align 4
  %pxsp1  = getelementptr inbounds [2 x [128 x float]], ptr addrspace(3) @ml_xs, i32 0, i32 0, i32 %xr1
  store float %pxsv1, ptr addrspace(3) %pxsp1, align 4
  %plep1  = getelementptr inbounds [128 x i32], ptr addrspace(3) @ml_ep, i32 0, i32 %xr1
  store i32 %prcv1, ptr addrspace(3) %plep1, align 4
  br label %pro_sync

pro_sync:
  %x_rp1  = phi ptr addrspace(1) [ undef, %pro_x1_z ], [ undef, %pro_x1_zs ], [ %x_rp1_p, %pro_x1_do ], [ %x_rp1_p, %pro_x1_sc ]
  %xs_rp1 = phi ptr addrspace(1) [ undef, %pro_x1_z ], [ undef, %pro_x1_zs ], [ %xs_rp1_p, %pro_x1_do ], [ %xs_rp1_p, %pro_x1_sc ]
  call fastcc void @ml_wg_bar()
  br label %k_loop

k_loop:
  %b   = phi i32 [ 0, %pro_sync ], [ %bn, %k_next ]
  %q00 = phi <8 x float> [ zeroinitializer, %pro_sync ], [ %q00_n, %k_next ]
  %q10 = phi <8 x float> [ zeroinitializer, %pro_sync ], [ %q10_n, %k_next ]
  %q01 = phi <8 x float> [ zeroinitializer, %pro_sync ], [ %q01_n, %k_next ]
  %q11 = phi <8 x float> [ zeroinitializer, %pro_sync ], [ %q11_n, %k_next ]
  %rw0 = phi <4 x i32>   [ %prw0, %pro_sync ], [ %nrw_n, %k_next ]
  %ck  = icmp ult i32 %b, %nblk
  br i1 %ck, label %k_body, label %store_out

k_body:
  %b64   = zext i32 %b to i64
  %slot  = and i32 %b, 1
  %nslot = xor i32 %slot, 1

  ; --- PHASE 0 (k=0..63, reads buf=0): store W_hi -> buf=1, prefetch X_hi, run 16 WMMAs, store X_hi -> buf=1, BAR #1! ---
  call fastcc void @st_w_hi1(<4 x i32> %rw0, i32 %g4, i32 %sw_c)
  %xk_hi0 = shl nuw i64 %b64, 7
  %xk_hi  = add nuw i64 %xk_hi0, 64
  br i1 %ok0, label %p0_ld0, label %p0_c1
p0_ld0:
  %pxh0 = getelementptr inbounds i8, ptr addrspace(1) %x_rp0, i64 %xk_hi
  %xh0_v = load <4 x i32>, ptr addrspace(1) %pxh0, align 16
  br label %p0_c1
p0_c1:
  %xh0 = phi <4 x i32> [ undef, %k_body ], [ %xh0_v, %p0_ld0 ]
  br i1 %ok1, label %p0_ld1, label %p0_wmma
p0_ld1:
  %pxh1 = getelementptr inbounds i8, ptr addrspace(1) %x_rp1, i64 %xk_hi
  %xh1_v = load <4 x i32>, ptr addrspace(1) %pxh1, align 16
  br label %p0_wmma
p0_wmma:
  %xh1 = phi <4 x i32> [ undef, %p0_c1 ], [ %xh1_v, %p0_ld1 ]
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br i1 %wave_act, label %p0_wdo, label %p0_st0
p0_wdo:
  %m_lo_w = call fastcc %iacc4_t @wmma_k64(i32 0, i32 %xa_r, i32 %xb_r, i32 %w0_r, i32 %w1_r, i32 %cs0, i32 %cs1, i32 %cs2, i32 %cs3, %iacc4_t zeroinitializer)
  br label %p0_st0
p0_st0:
  %m_lo = phi %iacc4_t [ zeroinitializer, %p0_wmma ], [ %m_lo_w, %p0_wdo ]
  br i1 %ok0, label %p0_sx0, label %p0_st1
p0_sx0:
  %plxh0 = getelementptr inbounds [2 x [128 x [4 x <4 x i32>]]], ptr addrspace(3) @ml_x, i32 0, i32 1, i32 %xr0, i32 %sw_c
  store <4 x i32> %xh0, ptr addrspace(3) %plxh0, align 16
  br label %p0_st1
p0_st1:
  br i1 %ok1, label %p0_sx1, label %p0_bar
p0_sx1:
  %plxh1 = getelementptr inbounds [2 x [128 x [4 x <4 x i32>]]], ptr addrspace(3) @ml_x, i32 0, i32 1, i32 %xr1, i32 %sw_c
  store <4 x i32> %xh1, ptr addrspace(3) %plxh1, align 16
  br label %p0_bar
p0_bar:
  call fastcc void @ml_wg_bar()

  ; --- PHASE 1 (k=64..127, reads buf=1): prefetch W[b+1]+X_lo[b+1], run 16 WMMAs+scale, store -> buf=0, BAR #2! ---
  %bn     = add nuw i32 %b, 1
  %has_nx = icmp ult i32 %bn, %nblk
  br i1 %has_nx, label %p1_pf, label %p1_wmma
p1_pf:
  %bn64  = zext i32 %bn to i64
  %nb_no = shl nuw i64 %bn64, 6
  %pn0   = getelementptr inbounds i8, ptr addrspace(1) %wn_row, i64 %nb_no
  %nrw_v = load <4 x i32>, ptr addrspace(1) %pn0, align 16
  br i1 %is_c0, label %p1_pfws, label %p1_pfx0
p1_pfws:
  %pws_n = getelementptr inbounds half, ptr addrspace(1) %ws_row, i64 %bn64
  %n_wdh = load half, ptr addrspace(1) %pws_n, align 2
  %n_wdf_v = fpext half %n_wdh to float
  br label %p1_pfx0
p1_pfx0:
  %n_wdf_p = phi float [ undef, %p1_pf ], [ %n_wdf_v, %p1_pfws ]
  %xk_n = shl nuw i64 %bn64, 7
  br i1 %ok0, label %p1_ld0, label %p1_pfx1
p1_ld0:
  %pxn0  = getelementptr inbounds i8, ptr addrspace(1) %x_rp0, i64 %xk_n
  %nx0_v = load <4 x i32>, ptr addrspace(1) %pxn0, align 16
  br i1 %is_c0, label %p1_lds0, label %p1_pfx1
p1_lds0:
  %pxsn0  = getelementptr inbounds float, ptr addrspace(1) %xs_rp0, i64 %bn64
  %nxs0_v = load float, ptr addrspace(1) %pxsn0, align 4
  br label %p1_pfx1
p1_pfx1:
  %nx0_p  = phi <4 x i32> [ undef, %p1_pfx0 ], [ %nx0_v, %p1_ld0 ], [ %nx0_v, %p1_lds0 ]
  %nxs0_p = phi float     [ undef, %p1_pfx0 ], [ undef, %p1_ld0 ], [ %nxs0_v, %p1_lds0 ]
  br i1 %ok1, label %p1_ld1, label %p1_wmma
p1_ld1:
  %pxn1  = getelementptr inbounds i8, ptr addrspace(1) %x_rp1, i64 %xk_n
  %nx1_v = load <4 x i32>, ptr addrspace(1) %pxn1, align 16
  br i1 %is_c0, label %p1_lds1, label %p1_wmma
p1_lds1:
  %pxsn1  = getelementptr inbounds float, ptr addrspace(1) %xs_rp1, i64 %bn64
  %nxs1_v = load float, ptr addrspace(1) %pxsn1, align 4
  br label %p1_wmma

p1_wmma:
  %nrw_n = phi <4 x i32> [ undef, %p0_bar ], [ %nrw_v, %p1_pfx1 ], [ %nrw_v, %p1_ld1 ], [ %nrw_v, %p1_lds1 ]
  %n_wdf = phi float     [ undef, %p0_bar ], [ %n_wdf_p, %p1_pfx1 ], [ %n_wdf_p, %p1_ld1 ], [ %n_wdf_p, %p1_lds1 ]
  %nx0   = phi <4 x i32> [ undef, %p0_bar ], [ %nx0_p, %p1_pfx1 ], [ %nx0_p, %p1_ld1 ], [ %nx0_p, %p1_lds1 ]
  %nxs0  = phi float     [ undef, %p0_bar ], [ %nxs0_p, %p1_pfx1 ], [ %nxs0_p, %p1_ld1 ], [ %nxs0_p, %p1_lds1 ]
  %nx1   = phi <4 x i32> [ undef, %p0_bar ], [ undef, %p1_pfx1 ], [ %nx1_v, %p1_ld1 ], [ %nx1_v, %p1_lds1 ]
  %nxs1  = phi float     [ undef, %p0_bar ], [ undef, %p1_pfx1 ], [ undef, %p1_ld1 ], [ %nxs1_v, %p1_lds1 ]
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br i1 %wave_act, label %p1_wdo, label %p1_wdone
p1_wdo:
  %m_hi  = call fastcc %iacc4_t @wmma_k64(i32 1, i32 %xa_r, i32 %xb_r, i32 %w0_r, i32 %w1_r, i32 %cs0, i32 %cs1, i32 %cs2, i32 %cs3, %iacc4_t %m_lo)
  %im00  = extractvalue %iacc4_t %m_hi, 0
  %im10  = extractvalue %iacc4_t %m_hi, 1
  %im01  = extractvalue %iacc4_t %m_hi, 2
  %im11  = extractvalue %iacc4_t %m_hi, 3

  %pwd0_l = getelementptr inbounds [2 x [64 x float]], ptr addrspace(3) @ml_ws, i32 0, i32 %slot, i32 %w0_r
  %pwd1_l = getelementptr inbounds [2 x [64 x float]], ptr addrspace(3) @ml_ws, i32 0, i32 %slot, i32 %w1_r
  %wd0    = load float, ptr addrspace(3) %pwd0_l, align 4
  %wd1    = load float, ptr addrspace(3) %pwd1_l, align 4
  %xsa    = call fastcc <8 x float> @ld_xsc8(i32 %slot, i32 %xsh_a)
  %xsb    = call fastcc <8 x float> @ld_xsc8(i32 %slot, i32 %xsh_b)
  %q00_w  = call fastcc <8 x float> @scale_acc(<8 x float> %q00, <8 x i32> %im00, float %wd0, <8 x float> %xsa)
  %q10_w  = call fastcc <8 x float> @scale_acc(<8 x float> %q10, <8 x i32> %im10, float %wd0, <8 x float> %xsb)
  %q01_w  = call fastcc <8 x float> @scale_acc(<8 x float> %q01, <8 x i32> %im01, float %wd1, <8 x float> %xsa)
  %q11_w  = call fastcc <8 x float> @scale_acc(<8 x float> %q11, <8 x i32> %im11, float %wd1, <8 x float> %xsb)
  br label %p1_wdone
p1_wdone:
  %q00_n = phi <8 x float> [ %q00, %p1_wmma ], [ %q00_w, %p1_wdo ]
  %q10_n = phi <8 x float> [ %q10, %p1_wmma ], [ %q10_w, %p1_wdo ]
  %q01_n = phi <8 x float> [ %q01, %p1_wmma ], [ %q01_w, %p1_wdo ]
  %q11_n = phi <8 x float> [ %q11, %p1_wmma ], [ %q11_w, %p1_wdo ]

  br i1 %has_nx, label %p1_st, label %k_next
p1_st:
  ; buf=0 & nslot have been DEAD since BAR #1 -> store IMMEDIATELY with ZERO pre-barrier!
  call fastcc void @st_w_lo1(<4 x i32> %nrw_n, i32 %g4, i32 %sw_c)
  br i1 %is_c0, label %p1_stws, label %p1_stx0
p1_stws:
  %pwsp = getelementptr inbounds [2 x [64 x float]], ptr addrspace(3) @ml_ws, i32 0, i32 %nslot, i32 %g4
  store float %n_wdf, ptr addrspace(3) %pwsp, align 4
  br label %p1_stx0
p1_stx0:
  br i1 %ok0, label %p1_sx0, label %p1_stx1
p1_sx0:
  %plxn0 = getelementptr inbounds [2 x [128 x [4 x <4 x i32>]]], ptr addrspace(3) @ml_x, i32 0, i32 0, i32 %xr0, i32 %sw_c
  store <4 x i32> %nx0, ptr addrspace(3) %plxn0, align 16
  br i1 %is_c0, label %p1_sxs0, label %p1_stx1
p1_sxs0:
  %pxspn0 = getelementptr inbounds [2 x [128 x float]], ptr addrspace(3) @ml_xs, i32 0, i32 %nslot, i32 %xr0
  store float %nxs0, ptr addrspace(3) %pxspn0, align 4
  br label %p1_stx1
p1_stx1:
  br i1 %ok1, label %p1_sx1, label %p1_sync
p1_sx1:
  %plxn1 = getelementptr inbounds [2 x [128 x [4 x <4 x i32>]]], ptr addrspace(3) @ml_x, i32 0, i32 0, i32 %xr1, i32 %sw_c
  store <4 x i32> %nx1, ptr addrspace(3) %plxn1, align 16
  br i1 %is_c0, label %p1_sxs1, label %p1_sync
p1_sxs1:
  %pxspn1 = getelementptr inbounds [2 x [128 x float]], ptr addrspace(3) @ml_xs, i32 0, i32 %nslot, i32 %xr1
  store float %nxs1, ptr addrspace(3) %pxspn1, align 4
  br label %p1_sync
p1_sync:
  call fastcc void @ml_wg_bar()
  br label %k_next

k_next:
  br label %k_loop

store_out:
  call fastcc void @ml_wg_bar()
  %ta   = add nuw i32 0, %m_base
  %tb   = add nuw i32 %ta, 16
  %elds = getelementptr inbounds [256 x <8 x float>], ptr addrspace(3) @ml_x, i32 0, i32 %tid
  %t8   = shl nuw i32 %tid, 3
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br label %ep_c
ep_c:
  %ec  = phi i32 [ 0, %store_out ], [ %ec_n, %ep_cn ]
  %mi  = and i32 %ec, 1
  %is_tb = icmp ne i32 %mi, 0
  %ni  = lshr i32 %ec, 1
  %is_n1 = icmp ne i32 %ni, 0
  %tc  = select i1 %is_tb, i32 %tb, i32 %ta
  %tc_ok = icmp ult i32 %tc, %cnt
  br i1 %tc_ok, label %ep_do, label %ep_cn
ep_do:
  %c1  = icmp eq i32 %ec, 1
  %v1  = select i1 %c1, <8 x float> %q10, <8 x float> %q00
  %c2  = icmp eq i32 %ec, 2
  %v2  = select i1 %c2, <8 x float> %q01, <8 x float> %v1
  %c3  = icmp eq i32 %ec, 3
  %ov8 = select i1 %c3, <8 x float> %q11, <8 x float> %v2
  store <8 x float> %ov8, ptr addrspace(3) %elds, align 16
  %ngc = select i1 %is_n1, i64 %ng1_64, i64 %ng0_64
  %r0c = add nuw i32 %tc, %half
  br label %ep_i
ep_i:
  %ei  = phi i32 [ 0, %ep_do ], [ %ei_n, %ep_in ]
  %i2  = shl nuw i32 %ei, 1
  %ri  = add nuw i32 %r0c, %i2
  %li  = add nuw i32 %t8, %ei
  %pe  = getelementptr inbounds [2048 x float], ptr addrspace(3) @ml_x, i32 0, i32 %li
  %vv  = load float, ptr addrspace(3) %pe, align 4
  call fastcc void @st1_ep(float %vv, ptr addrspace(1) %y_sel, i32 %ri, i32 %cnt, i64 %ngc, i64 %N64, i1 %out_bf)
  br label %ep_in
ep_in:
  %ei_n = add nuw i32 %ei, 1
  %cei  = icmp ult i32 %ei_n, 8
  br i1 %cei, label %ep_i, label %ep_cn, !llvm.loop !0
ep_cn:
  %ec_n = add nuw i32 %ec, 1
  %cec  = icmp ult i32 %ec_n, 4
  br i1 %cec, label %ep_c, label %exit, !llvm.loop !0

exit:
  ret void
}

define amdgpu_kernel void @ple_blk1_gate_w32(
    ptr addrspace(1) %res_hc,                       ; [B, 8192] F32 (in-out)
    ptr addrspace(1) noalias readonly %ple_key,     ; [B, 8192] F32
    ptr addrspace(1) noalias readonly %ple_val,     ; [B, 2048] F32
    ptr addrspace(1) noalias readonly %w_nk,        ; [8192] F32
    ptr addrspace(1) noalias readonly %w_nq,        ; [8192] F32
    ptr addrspace(1) noalias readonly %w_nc,        ; [8192] F32
    ptr addrspace(1) noalias writeonly %norm_g_out, ; [B, 8192] F32
    float %eps) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x() ; 0..127
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x(); 0..(B*4 - 1)
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %b     = lshr i32 %gid, 2
  %s     = and i32 %gid, 3
  %b64   = zext i32 %b to i64
  %s64   = zext i32 %s to i64
  %b8k   = shl i64 %b64, 13
  %b2k   = shl i64 %b64, 11
  %s2k   = shl i64 %s64, 11
  %bs_o  = add i64 %b8k, %s2k
  %p_res = getelementptr inbounds float, ptr addrspace(1) %res_hc,     i64 %bs_o
  %p_pk  = getelementptr inbounds float, ptr addrspace(1) %ple_key,    i64 %bs_o
  %p_pv  = getelementptr inbounds float, ptr addrspace(1) %ple_val,    i64 %b2k
  %p_wnk = getelementptr inbounds float, ptr addrspace(1) %w_nk,       i64 %s2k
  %p_wnq = getelementptr inbounds float, ptr addrspace(1) %w_nq,       i64 %s2k
  %p_wnc = getelementptr inbounds float, ptr addrspace(1) %w_nc,       i64 %s2k
  %p_ngo = getelementptr inbounds float, ptr addrspace(1) %norm_g_out, i64 %bs_o
  %is_l0 = icmp eq i32 %lane, 0
  br label %p1_loop

p1_loop:
  %i1  = phi i32   [ %tid, %entry ], [ %i1_n, %p1_body ]
  %sk  = phi float [ 0.0,  %entry ], [ %sk_n, %p1_body ]
  %sq  = phi float [ 0.0,  %entry ], [ %sq_n, %p1_body ]
  %c1  = icmp ult i32 %i1, 2048
  br i1 %c1, label %p1_body, label %p1_red

p1_body:
  %i1_64 = zext i32 %i1 to i64
  %pk1   = getelementptr inbounds float, ptr addrspace(1) %p_pk,  i64 %i1_64
  %pq1   = getelementptr inbounds float, ptr addrspace(1) %p_res, i64 %i1_64
  %vk1   = load float, ptr addrspace(1) %pk1, align 4
  %vq1   = load float, ptr addrspace(1) %pq1, align 4
  %sk_n  = call float @llvm.fma.f32(float %vk1, float %vk1, float %sk)
  %sq_n  = call float @llvm.fma.f32(float %vq1, float %vq1, float %sq)
  %i1_n  = add i32 %i1, 128
  br label %p1_loop

p1_red:
  %wsk = call float @w32_sum(float %sk)
  %wsq = call float @w32_sum(float %sq)
  br i1 %is_l0, label %p1_st, label %p1_bar

p1_st:
  %wsk_p = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 %wave
  %w4    = add i32 %wave, 4
  %wsq_p = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 %w4
  store float %wsk, ptr addrspace(3) %wsk_p, align 4
  store float %wsq, ptr addrspace(3) %wsq_p, align 4
  br label %p1_bar

p1_bar:
  call void @wg_barrier()
  %sk0 = load float, ptr addrspace(3) @lds_am_v, align 4
  %sk1 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 1), align 4
  %sk2 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 2), align 4
  %sk3 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 3), align 4
  %sk_tot = fadd float %sk0, %sk1
  %sk_t2  = fadd float %sk2, %sk3
  %sk_all = fadd float %sk_tot, %sk_t2
  %sk_mn  = fmul float %sk_all, 0x3F40000000000000 ; 1/2048
  %sk_me  = fadd float %sk_mn, %eps
  %sk_rt  = call float @llvm.sqrt.f32(float %sk_me)
  %inv_k  = call float @llvm.amdgcn.rcp.f32(float %sk_rt)

  %sq0 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 4), align 4
  %sq1 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 5), align 4
  %sq2 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 6), align 4
  %sq3 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 7), align 4
  %sq_tot = fadd float %sq0, %sq1
  %sq_t2  = fadd float %sq2, %sq3
  %sq_all = fadd float %sq_tot, %sq_t2
  %sq_mn  = fmul float %sq_all, 0x3F40000000000000
  %sq_me  = fadd float %sq_mn, %eps
  %sq_rt  = call float @llvm.sqrt.f32(float %sq_me)
  %inv_q  = call float @llvm.amdgcn.rcp.f32(float %sq_rt)
  %inv_kq = fmul float %inv_k, %inv_q
  call void @wg_barrier()
  br label %p2_loop

p2_loop:
  %i2  = phi i32   [ %tid, %p1_bar ], [ %i2_n, %p2_body ]
  %dot = phi float [ 0.0,  %p1_bar ], [ %dot_n, %p2_body ]
  %spv = phi float [ 0.0,  %p1_bar ], [ %spv_n, %p2_body ]
  %c2  = icmp ult i32 %i2, 2048
  br i1 %c2, label %p2_body, label %p2_red

p2_body:
  %i2_64 = zext i32 %i2 to i64
  %pk2   = getelementptr inbounds float, ptr addrspace(1) %p_pk,  i64 %i2_64
  %pq2   = getelementptr inbounds float, ptr addrspace(1) %p_res, i64 %i2_64
  %pv2   = getelementptr inbounds float, ptr addrspace(1) %p_pv,  i64 %i2_64
  %pnk2  = getelementptr inbounds float, ptr addrspace(1) %p_wnk, i64 %i2_64
  %pnq2  = getelementptr inbounds float, ptr addrspace(1) %p_wnq, i64 %i2_64
  %vk2   = load float, ptr addrspace(1) %pk2,  align 4
  %vq2   = load float, ptr addrspace(1) %pq2,  align 4
  %vv2   = load float, ptr addrspace(1) %pv2,  align 4
  %nk2   = load float, ptr addrspace(1) %pnk2, align 4
  %nq2   = load float, ptr addrspace(1) %pnq2, align 4
  %kn2   = fmul float %vk2, %nk2
  %qn2   = fmul float %vq2, %nq2
  %dot_n = call float @llvm.fma.f32(float %kn2, float %qn2, float %dot)
  %spv_n = call float @llvm.fma.f32(float %vv2, float %vv2, float %spv)
  %i2_n  = add i32 %i2, 128
  br label %p2_loop

p2_red:
  %wdot = call float @w32_sum(float %dot)
  %wspv = call float @w32_sum(float %spv)
  br i1 %is_l0, label %p2_st, label %p2_bar

p2_st:
  %wd_p = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 %wave
  %ws_i = add i32 %wave, 4
  %ws_p = getelementptr inbounds [8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 %ws_i
  store float %wdot, ptr addrspace(3) %wd_p, align 4
  store float %wspv, ptr addrspace(3) %ws_p, align 4
  br label %p2_bar

p2_bar:
  call void @wg_barrier()
  %d0 = load float, ptr addrspace(3) @lds_am_v, align 4
  %d1 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 1), align 4
  %d2 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 2), align 4
  %d3 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 3), align 4
  %dt01 = fadd float %d0, %d1
  %dt23 = fadd float %d2, %d3
  %dt_a = fadd float %dt01, %dt23
  %dot_s = fmul float %dt_a, %inv_kq
  ; 1 / sqrt(2048.0) = 0.02209708691207961
  %sv   = fmul float %dot_s, 0x3F96A09E60000000
  %asv  = call float @llvm.fabs.f32(float %sv)
  %asvc = call float @llvm.maxnum.f32(float %asv, float 0x3EB0C6F7A0000000) ; 1e-6
  %mag  = call float @llvm.sqrt.f32(float %asvc)
  %pos  = fcmp oge float %sv, 0.0
  %nmag = fneg float %mag
  %sg   = select i1 %pos, float %mag, float %nmag
  %nsg  = fneg float %sg
  %ex   = call float @fast_exp(float %nsg)
  %den  = fadd float 1.0, %ex
  %gate = call float @llvm.amdgcn.rcp.f32(float %den)

  %v0 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 4), align 4
  %v1 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 5), align 4
  %v2 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 6), align 4
  %v3 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @lds_am_v, i32 0, i32 7), align 4
  %vt01 = fadd float %v0, %v1
  %vt23 = fadd float %v2, %v3
  %spv_a = fadd float %vt01, %vt23
  %g2    = fmul float %gate, %gate
  %sg2   = fmul float %spv_a, %g2
  %sc_mn = fmul float %sg2, 0x3F40000000000000
  %sc_me = fadd float %sc_mn, %eps
  %sc_rt = call float @llvm.sqrt.f32(float %sc_me)
  %inv_c = call float @llvm.amdgcn.rcp.f32(float %sc_rt)
  %g_ic  = fmul float %gate, %inv_c
  br label %p3_loop

p3_loop:
  %i3 = phi i32 [ %tid, %p2_bar ], [ %i3_n, %p3_body ]
  %c3 = icmp ult i32 %i3, 2048
  br i1 %c3, label %p3_body, label %exit

p3_body:
  %i3_64 = zext i32 %i3 to i64
  %pr3   = getelementptr inbounds float, ptr addrspace(1) %p_res, i64 %i3_64
  %pv3   = getelementptr inbounds float, ptr addrspace(1) %p_pv,  i64 %i3_64
  %pnc3  = getelementptr inbounds float, ptr addrspace(1) %p_wnc, i64 %i3_64
  %png3  = getelementptr inbounds float, ptr addrspace(1) %p_ngo, i64 %i3_64
  %vr3   = load float, ptr addrspace(1) %pr3,  align 4
  %vv3   = load float, ptr addrspace(1) %pv3,  align 4
  %nc3   = load float, ptr addrspace(1) %pnc3, align 4
  %gv3   = fmul float %vv3, %gate
  %rn3   = fadd float %vr3, %gv3
  store float %rn3, ptr addrspace(1) %pr3, align 4
  %ng3a  = fmul float %vv3, %g_ic
  %ng3   = fmul float %ng3a, %nc3
  store float %ng3, ptr addrspace(1) %png3, align 4
  %i3_n  = add i32 %i3, 128
  br label %p3_loop

exit:
  ret void
}

; ---------- 63. Track A1: 100%-Parallel Dilated-3 Causal Conv1D for blk.1 PLE (Prefill / In-Place) ----------
; Grid = ((B + 15) / 16) * 32 * 256, WG = 256. Reads norm_g[B, 8192] + hist_in[9, 8192], adds silu(conv) to res_hc[B, 8192]!
define amdgpu_kernel void @ple_blk1_conv_par_w32(
    ptr addrspace(1) noalias readonly %norm_g,   ; [B, 8192] F32
    ptr addrspace(1) noalias readonly %hist_in,  ; [9, 8192] F32
    ptr addrspace(1) noalias readonly %w_conv16, ; [8192, 4] FP16
    ptr addrspace(1) %res_hc,                    ; [B, 8192] F32 (in-out)
    i32 %B) #2 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %blk   = lshr i32 %gid, 5
  %cg    = and i32 %gid, 31
  %cg256 = shl i32 %cg, 8
  %ch    = add i32 %cg256, %tid
  %ch64  = zext i32 %ch to i64
  %b0    = shl i32 %blk, 4
  %b0p16 = add i32 %b0, 16
  %lt_b  = icmp ult i32 %b0p16, %B
  %b_end = select i1 %lt_b, i32 %b0p16, i32 %B
  %has_w = icmp ult i32 %b0, %b_end
  br i1 %has_w, label %setup, label %exit

setup:
  %w_off = shl i64 %ch64, 2
  %pw    = getelementptr inbounds half, ptr addrspace(1) %w_conv16, i64 %w_off
  %wh4   = load <4 x half>, ptr addrspace(1) %pw, align 8
  %wf4   = fpext <4 x half> %wh4 to <4 x float>
  %w0    = extractelement <4 x float> %wf4, i32 0
  %w1    = extractelement <4 x float> %wf4, i32 1
  %w2    = extractelement <4 x float> %wf4, i32 2
  %w3    = extractelement <4 x float> %wf4, i32 3
  br label %bloop

bloop:
  %b  = phi i32 [ %b0, %setup ], [ %bn, %bbody ]
  %cb = icmp ult i32 %b, %b_end
  br i1 %cb, label %bbody, label %exit

bbody:
  ; Tap 0: (b >= 9) ? norm_g[b - 9, ch] : hist_in[b, ch]
  %g9   = icmp uge i32 %b, 9
  %bm9  = sub i32 %b, 9
  %t0_i = select i1 %g9, i32 %bm9, i32 %b
  %t0_p = select i1 %g9, ptr addrspace(1) %norm_g, ptr addrspace(1) %hist_in
  %t0_6 = zext i32 %t0_i to i64
  %t0_s = shl i64 %t0_6, 13
  %t0_o = add i64 %t0_s, %ch64
  %p0   = getelementptr inbounds float, ptr addrspace(1) %t0_p, i64 %t0_o
  %x0   = load float, ptr addrspace(1) %p0, align 4

  ; Tap 1: (b >= 6) ? norm_g[b - 6, ch] : hist_in[b + 3, ch]
  %g6   = icmp uge i32 %b, 6
  %bm6  = sub i32 %b, 6
  %bp3  = add i32 %b, 3
  %t1_i = select i1 %g6, i32 %bm6, i32 %bp3
  %t1_p = select i1 %g6, ptr addrspace(1) %norm_g, ptr addrspace(1) %hist_in
  %t1_6 = zext i32 %t1_i to i64
  %t1_s = shl i64 %t1_6, 13
  %t1_o = add i64 %t1_s, %ch64
  %p1   = getelementptr inbounds float, ptr addrspace(1) %t1_p, i64 %t1_o
  %x1   = load float, ptr addrspace(1) %p1, align 4

  ; Tap 2: (b >= 3) ? norm_g[b - 3, ch] : hist_in[b + 6, ch]
  %g3   = icmp uge i32 %b, 3
  %bm3  = sub i32 %b, 3
  %bp6  = add i32 %b, 6
  %t2_i = select i1 %g3, i32 %bm3, i32 %bp6
  %t2_p = select i1 %g3, ptr addrspace(1) %norm_g, ptr addrspace(1) %hist_in
  %t2_6 = zext i32 %t2_i to i64
  %t2_s = shl i64 %t2_6, 13
  %t2_o = add i64 %t2_s, %ch64
  %p2   = getelementptr inbounds float, ptr addrspace(1) %t2_p, i64 %t2_o
  %x2   = load float, ptr addrspace(1) %p2, align 4

  %b64  = zext i32 %b to i64
  %b8k  = shl i64 %b64, 13
  %boff = add i64 %b8k, %ch64
  %p3   = getelementptr inbounds float, ptr addrspace(1) %norm_g, i64 %boff
  %x3   = load float, ptr addrspace(1) %p3, align 4

  %a0   = fmul float %x0, %w0
  %a1   = call float @llvm.fma.f32(float %x1, float %w1, float %a0)
  %a2   = call float @llvm.fma.f32(float %x2, float %w2, float %a1)
  %a3   = call float @llvm.fma.f32(float %x3, float %w3, float %a2)
  %co   = call float @silu_f32(float %a3)

  %pr   = getelementptr inbounds float, ptr addrspace(1) %res_hc, i64 %boff
  %rv   = load float, ptr addrspace(1) %pr, align 4
  %rn   = fadd float %rv, %co
  store float %rn, ptr addrspace(1) %pr, align 4
  %bn   = add i32 %b, 1
  br label %bloop

exit:
  ret void
}

; Helper: load hist_or_norm(B, k, ch64)
define internal fastcc float @ple_tap_load(ptr addrspace(1) %norm_g, ptr addrspace(1) %hist, i32 %B, i32 %k, i64 %ch64) alwaysinline {
  %s   = add i32 %B, %k
  %g9  = icmp uge i32 %s, 9
  %m9  = sub i32 %s, 9
  %idx = select i1 %g9, i32 %m9, i32 %s
  %ptr = select i1 %g9, ptr addrspace(1) %norm_g, ptr addrspace(1) %hist
  %i64 = zext i32 %idx to i64
  %i8k = shl i64 %i64, 13
  %off = add i64 %i8k, %ch64
  %pe  = getelementptr inbounds float, ptr addrspace(1) %ptr, i64 %off
  %v   = load float, ptr addrspace(1) %pe, align 4
  ret float %v
}

; ---------- 64. Track A1: Race-Free In-Place blk.1 PLE History Commit (any B >= 1) ----------
; Grid = 8192, WG = 256. Loads all 9 new rows into VGPRs BEFORE writing back to hist_inout[9, 8192]!
define amdgpu_kernel void @ple_blk1_conv_save_w32(
    ptr addrspace(1) noalias readonly %norm_g,
    ptr addrspace(1) %hist_inout,
    i32 %B) #2 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %g256 = shl i32 %gid, 8
  %ch   = add i32 %g256, %tid
  %ch64 = zext i32 %ch to i64
  %v0 = call fastcc float @ple_tap_load(ptr addrspace(1) %norm_g, ptr addrspace(1) %hist_inout, i32 %B, i32 0, i64 %ch64)
  %v1 = call fastcc float @ple_tap_load(ptr addrspace(1) %norm_g, ptr addrspace(1) %hist_inout, i32 %B, i32 1, i64 %ch64)
  %v2 = call fastcc float @ple_tap_load(ptr addrspace(1) %norm_g, ptr addrspace(1) %hist_inout, i32 %B, i32 2, i64 %ch64)
  %v3 = call fastcc float @ple_tap_load(ptr addrspace(1) %norm_g, ptr addrspace(1) %hist_inout, i32 %B, i32 3, i64 %ch64)
  %v4 = call fastcc float @ple_tap_load(ptr addrspace(1) %norm_g, ptr addrspace(1) %hist_inout, i32 %B, i32 4, i64 %ch64)
  %v5 = call fastcc float @ple_tap_load(ptr addrspace(1) %norm_g, ptr addrspace(1) %hist_inout, i32 %B, i32 5, i64 %ch64)
  %v6 = call fastcc float @ple_tap_load(ptr addrspace(1) %norm_g, ptr addrspace(1) %hist_inout, i32 %B, i32 6, i64 %ch64)
  %v7 = call fastcc float @ple_tap_load(ptr addrspace(1) %norm_g, ptr addrspace(1) %hist_inout, i32 %B, i32 7, i64 %ch64)
  %v8 = call fastcc float @ple_tap_load(ptr addrspace(1) %norm_g, ptr addrspace(1) %hist_inout, i32 %B, i32 8, i64 %ch64)

  %p0 = getelementptr inbounds float, ptr addrspace(1) %hist_inout, i64 %ch64
  %p1 = getelementptr inbounds float, ptr addrspace(1) %p0, i64 8192
  %p2 = getelementptr inbounds float, ptr addrspace(1) %p0, i64 16384
  %p3 = getelementptr inbounds float, ptr addrspace(1) %p0, i64 24576
  %p4 = getelementptr inbounds float, ptr addrspace(1) %p0, i64 32768
  %p5 = getelementptr inbounds float, ptr addrspace(1) %p0, i64 40960
  %p6 = getelementptr inbounds float, ptr addrspace(1) %p0, i64 49152
  %p7 = getelementptr inbounds float, ptr addrspace(1) %p0, i64 57344
  %p8 = getelementptr inbounds float, ptr addrspace(1) %p0, i64 65536
  store float %v0, ptr addrspace(1) %p0, align 4
  store float %v1, ptr addrspace(1) %p1, align 4
  store float %v2, ptr addrspace(1) %p2, align 4
  store float %v3, ptr addrspace(1) %p3, align 4
  store float %v4, ptr addrspace(1) %p4, align 4
  store float %v5, ptr addrspace(1) %p5, align 4
  store float %v6, ptr addrspace(1) %p6, align 4
  store float %v7, ptr addrspace(1) %p7, align 4
  store float %v8, ptr addrspace(1) %p8, align 4
  ret void
}

; ---------- 65. Track A1: 9-Slot Speculative Ring Conv1D for blk.1 PLE (B=2..8, 0 CPU wakeups!) ----------
; Grid = 8192, WG = 256. ring_base = [9, 9, 8192] F32 (slot stride = 73728 floats = 288 KB).
define amdgpu_kernel void @ple_blk1_conv_ring_w32(
    ptr addrspace(1) noalias readonly %norm_g,   ; [B, 8192] F32
    ptr addrspace(1) %ring_all,                  ; [max_sess, 9, 9, 8192] or [9, 9, 8192] F32
    ptr addrspace(1) noalias readonly %w_conv16, ; [8192, 4] FP16
    ptr addrspace(1) %res_hc,                    ; [B, 8192] F32 (in-out)
    ptr addrspace(1) noalias readonly %cb_meta,
    i32 %slot_in_arg,
    i32 %B_arg,
    i32 %branch_split_arg) #2 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %a     = lshr i32 %gid, 5
  %lgid  = and i32 %gid, 31
  %g256  = shl i32 %lgid, 8
  %ch    = add i32 %g256, %tid
  %ch64  = zext i32 %ch to i64
  %is_cb = icmp ne ptr addrspace(1) %cb_meta, null
  br i1 %is_cb, label %ld_cb, label %ld_sg
ld_cb:
  %a64   = zext i32 %a to i64
  %i_sid = add i64 %a64, 128
  %i_off = add i64 %a64, 136
  %i_bs  = add i64 %a64, 144
  %i_sl  = add i64 %a64, 160
  %psid  = getelementptr inbounds i32, ptr addrspace(1) %cb_meta, i64 %i_sid
  %poff  = getelementptr inbounds i32, ptr addrspace(1) %cb_meta, i64 %i_off
  %pbs   = getelementptr inbounds i32, ptr addrspace(1) %cb_meta, i64 %i_bs
  %psl   = getelementptr inbounds i32, ptr addrspace(1) %cb_meta, i64 %i_sl
  %sid   = load i32, ptr addrspace(1) %psid, align 4
  %toff_c = load i32, ptr addrspace(1) %poff, align 4
  %B_c   = load i32, ptr addrspace(1) %pbs, align 4
  %sl_c  = load i32, ptr addrspace(1) %psl, align 4
  %sid64 = zext i32 %sid to i64
  %so_s  = mul i64 %sid64, 663552
  %rb_c  = getelementptr inbounds float, ptr addrspace(1) %ring_all, i64 %so_s
  br label %meta_ok
ld_sg:
  br label %meta_ok
meta_ok:
  %ring_base    = phi ptr addrspace(1) [ %rb_c, %ld_cb ], [ %ring_all, %ld_sg ]
  %toff         = phi i32 [ %toff_c, %ld_cb ], [ 0, %ld_sg ]
  %B            = phi i32 [ %B_c, %ld_cb ], [ %B_arg, %ld_sg ]
  %slot_in      = phi i32 [ %sl_c, %ld_cb ], [ %slot_in_arg, %ld_sg ]
  %branch_split = phi i32 [ 0, %ld_cb ], [ %branch_split_arg, %ld_sg ]

  %w_off = shl i64 %ch64, 2
  %pw    = getelementptr inbounds half, ptr addrspace(1) %w_conv16, i64 %w_off
  %wh4   = load <4 x half>, ptr addrspace(1) %pw, align 8
  %wf4   = fpext <4 x half> %wh4 to <4 x float>
  %w0    = extractelement <4 x float> %wf4, i32 0
  %w1    = extractelement <4 x float> %wf4, i32 1
  %w2    = extractelement <4 x float> %wf4, i32 2
  %w3    = extractelement <4 x float> %wf4, i32 3

  %si64  = zext i32 %slot_in to i64
  %sio   = mul i64 %si64, 73728
  %rb0   = add i64 %sio, %ch64
  %pr0   = getelementptr inbounds float, ptr addrspace(1) %ring_base, i64 %rb0
  %pr1   = getelementptr inbounds float, ptr addrspace(1) %pr0, i64 8192
  %pr2   = getelementptr inbounds float, ptr addrspace(1) %pr0, i64 16384
  %pr3   = getelementptr inbounds float, ptr addrspace(1) %pr0, i64 24576
  %pr4   = getelementptr inbounds float, ptr addrspace(1) %pr0, i64 32768
  %pr5   = getelementptr inbounds float, ptr addrspace(1) %pr0, i64 40960
  %pr6   = getelementptr inbounds float, ptr addrspace(1) %pr0, i64 49152
  %pr7   = getelementptr inbounds float, ptr addrspace(1) %pr0, i64 57344
  %pr8   = getelementptr inbounds float, ptr addrspace(1) %pr0, i64 65536
  %h0_0  = load float, ptr addrspace(1) %pr0, align 4
  %h1_0  = load float, ptr addrspace(1) %pr1, align 4
  %h2_0  = load float, ptr addrspace(1) %pr2, align 4
  %h3_0  = load float, ptr addrspace(1) %pr3, align 4
  %h4_0  = load float, ptr addrspace(1) %pr4, align 4
  %h5_0  = load float, ptr addrspace(1) %pr5, align 4
  %h6_0  = load float, ptr addrspace(1) %pr6, align 4
  %h7_0  = load float, ptr addrspace(1) %pr7, align 4
  %h8_0  = load float, ptr addrspace(1) %pr8, align 4
  %bs_on = icmp ne i32 %branch_split, 0
  %s1_0  = add i32 %slot_in, 1
  %s1_9  = urem i32 %s1_0, 9
  %s1_64 = zext i32 %s1_9 to i64
  %s1_o  = mul i64 %s1_64, 73728
  %r1_b  = add i64 %s1_o, %ch64
  br label %bloop

bloop:
  %b   = phi i32   [ 0,    %meta_ok ], [ %bn, %bnext ]
  %h0p = phi float [ %h0_0, %meta_ok ], [ %h1, %bnext ]
  %h1p = phi float [ %h1_0, %meta_ok ], [ %h2, %bnext ]
  %h2p = phi float [ %h2_0, %meta_ok ], [ %h3, %bnext ]
  %h3p = phi float [ %h3_0, %meta_ok ], [ %h4, %bnext ]
  %h4p = phi float [ %h4_0, %meta_ok ], [ %h5, %bnext ]
  %h5p = phi float [ %h5_0, %meta_ok ], [ %h6, %bnext ]
  %h6p = phi float [ %h6_0, %meta_ok ], [ %h7, %bnext ]
  %h7p = phi float [ %h7_0, %meta_ok ], [ %h8, %bnext ]
  %h8p = phi float [ %h8_0, %meta_ok ], [ %xb, %bnext ]
  %cb  = icmp ult i32 %b, %B
  br i1 %cb, label %bchk, label %exit

bchk:
  %eq_bs = icmp eq i32 %b, %branch_split
  %do_rs = and i1 %bs_on, %eq_bs
  br i1 %do_rs, label %brst, label %bbody

brst:
  %rr0 = getelementptr inbounds float, ptr addrspace(1) %ring_base, i64 %r1_b
  %rr1 = getelementptr inbounds float, ptr addrspace(1) %rr0, i64 8192
  %rr2 = getelementptr inbounds float, ptr addrspace(1) %rr0, i64 16384
  %rr3 = getelementptr inbounds float, ptr addrspace(1) %rr0, i64 24576
  %rr4 = getelementptr inbounds float, ptr addrspace(1) %rr0, i64 32768
  %rr5 = getelementptr inbounds float, ptr addrspace(1) %rr0, i64 40960
  %rr6 = getelementptr inbounds float, ptr addrspace(1) %rr0, i64 49152
  %rr7 = getelementptr inbounds float, ptr addrspace(1) %rr0, i64 57344
  %rr8 = getelementptr inbounds float, ptr addrspace(1) %rr0, i64 65536
  %rh0 = load float, ptr addrspace(1) %rr0, align 4
  %rh1 = load float, ptr addrspace(1) %rr1, align 4
  %rh2 = load float, ptr addrspace(1) %rr2, align 4
  %rh3 = load float, ptr addrspace(1) %rr3, align 4
  %rh4 = load float, ptr addrspace(1) %rr4, align 4
  %rh5 = load float, ptr addrspace(1) %rr5, align 4
  %rh6 = load float, ptr addrspace(1) %rr6, align 4
  %rh7 = load float, ptr addrspace(1) %rr7, align 4
  %rh8 = load float, ptr addrspace(1) %rr8, align 4
  br label %bbody

bbody:
  %h0 = phi float [ %h0p, %bchk ], [ %rh0, %brst ]
  %h1 = phi float [ %h1p, %bchk ], [ %rh1, %brst ]
  %h2 = phi float [ %h2p, %bchk ], [ %rh2, %brst ]
  %h3 = phi float [ %h3p, %bchk ], [ %rh3, %brst ]
  %h4 = phi float [ %h4p, %bchk ], [ %rh4, %brst ]
  %h5 = phi float [ %h5p, %bchk ], [ %rh5, %brst ]
  %h6 = phi float [ %h6p, %bchk ], [ %rh6, %brst ]
  %h7 = phi float [ %h7p, %bchk ], [ %rh7, %brst ]
  %h8 = phi float [ %h8p, %bchk ], [ %rh8, %brst ]
  %gb   = add i32 %toff, %b
  %b64  = zext i32 %gb to i64
  %b8k  = shl i64 %b64, 13
  %boff = add i64 %b8k, %ch64
  %px   = getelementptr inbounds float, ptr addrspace(1) %norm_g, i64 %boff
  %xb   = load float, ptr addrspace(1) %px, align 4

  %a0   = fmul float %h0, %w0
  %a1   = call float @llvm.fma.f32(float %h3, float %w1, float %a0)
  %a2   = call float @llvm.fma.f32(float %h6, float %w2, float %a1)
  %a3   = call float @llvm.fma.f32(float %xb, float %w3, float %a2)
  %co   = call float @silu_f32(float %a3)

  %pres = getelementptr inbounds float, ptr addrspace(1) %res_hc, i64 %boff
  %rv   = load float, ptr addrspace(1) %pres, align 4
  %rn   = fadd float %rv, %co
  store float %rn, ptr addrspace(1) %pres, align 4

  %bn   = add i32 %b, 1
  %sr9  = call i32 @ring9_ckpt_slot(i32 %slot_in, i32 %bn, i32 %B)
  %do_w = icmp sge i32 %sr9, 0
  br i1 %do_w, label %wr_st, label %bnext

wr_st:
  %sr64 = zext i32 %sr9 to i64
  %sro  = mul i64 %sr64, 73728
  %wob  = add i64 %sro, %ch64
  %pw0  = getelementptr inbounds float, ptr addrspace(1) %ring_base, i64 %wob
  %pw1  = getelementptr inbounds float, ptr addrspace(1) %pw0, i64 8192
  %pw2  = getelementptr inbounds float, ptr addrspace(1) %pw0, i64 16384
  %pw3  = getelementptr inbounds float, ptr addrspace(1) %pw0, i64 24576
  %pw4  = getelementptr inbounds float, ptr addrspace(1) %pw0, i64 32768
  %pw5  = getelementptr inbounds float, ptr addrspace(1) %pw0, i64 40960
  %pw6  = getelementptr inbounds float, ptr addrspace(1) %pw0, i64 49152
  %pw7  = getelementptr inbounds float, ptr addrspace(1) %pw0, i64 57344
  %pw8  = getelementptr inbounds float, ptr addrspace(1) %pw0, i64 65536
  store float %h1, ptr addrspace(1) %pw0, align 4
  store float %h2, ptr addrspace(1) %pw1, align 4
  store float %h3, ptr addrspace(1) %pw2, align 4
  store float %h4, ptr addrspace(1) %pw3, align 4
  store float %h5, ptr addrspace(1) %pw4, align 4
  store float %h6, ptr addrspace(1) %pw5, align 4
  store float %h7, ptr addrspace(1) %pw6, align 4
  store float %h8, ptr addrspace(1) %pw7, align 4
  store float %xb, ptr addrspace(1) %pw8, align 4
  br label %bnext

bnext:
  br label %bloop

exit:
  ret void
}

; ---------- 65b. Track B10: DDTree Branch-B Paged KV Compaction (1 WG=128 per QSA layer, overlap-safe!) ----------
define amdgpu_kernel void @qsa_kv_copy_branch_w32(
    ptr addrspace(1) %k_cache,
    ptr addrspace(1) %v_cache,
    ptr addrspace(1) %k_sc,
    ptr addrspace(1) %v_sc,
    ptr addrspace(1) noalias readonly %page_table,
    i32 %base_pos,
    i32 %branch_split,
    i32 %count) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %t4    = shl i32 %tid, 2
  %t4_64 = zext i32 %t4 to i64
  %ksci  = ptrtoint ptr addrspace(1) %k_sc to i64
  %vsci  = ptrtoint ptr addrspace(1) %v_sc to i64
  %is_q8 = icmp ne i64 %ksci, 0
  %is_q4 = trunc i64 %ksci to i1
  %kscl  = and i64 %ksci, -2
  %vscl  = and i64 %vsci, -2
  %ksc_c = inttoptr i64 %kscl to ptr addrspace(1)
  %vsc_c = inttoptr i64 %vscl to ptr addrspace(1)
  %is_t2 = icmp ult i32 %tid, 2
  %is_t16 = icmp ult i32 %tid, 16
  %tid64 = zext i32 %tid to i64
  br label %kloop

kloop:
  %k  = phi i32 [ 0, %entry ], [ %kn, %knext ]
  %ck = icmp ult i32 %k, %count
  br i1 %ck, label %kbody, label %exit

kbody:
  %sp0   = add i32 %base_pos, %branch_split
  %spos  = add i32 %sp0, %k
  %dp0   = add i32 %base_pos, 1
  %dpos  = add i32 %dp0, %k
  %spg   = lshr i32 %spos, 4
  %spg64 = zext i32 %spg to i64
  %pspg  = getelementptr inbounds i32, ptr addrspace(1) %page_table, i64 %spg64
  %sphys = load i32, ptr addrspace(1) %pspg, align 4
  %sph16 = shl i32 %sphys, 4
  %stinp = and i32 %spos, 15
  %sslot = or i32 %sph16, %stinp
  %ss64  = zext i32 %sslot to i64
  %ss512 = shl i64 %ss64, 9
  %soff  = add i64 %ss512, %t4_64

  %dpg   = lshr i32 %dpos, 4
  %dpg64 = zext i32 %dpg to i64
  %pdpg  = getelementptr inbounds i32, ptr addrspace(1) %page_table, i64 %dpg64
  %dphys = load i32, ptr addrspace(1) %pdpg, align 4
  %dph16 = shl i32 %dphys, 4
  %dtinp = and i32 %dpos, 15
  %dslot = or i32 %dph16, %dtinp
  %ds64  = zext i32 %dslot to i64
  %ds512 = shl i64 %ds64, 9
  %doff  = add i64 %ds512, %t4_64
  br i1 %is_q8, label %cp_q_disp, label %cp_f16

cp_q_disp:
  br i1 %is_q4, label %cp_q4, label %cp_q8

cp_q4:
  %soff4 = lshr i64 %soff, 1
  %doff4 = lshr i64 %doff, 1
  %q4ks = getelementptr inbounds i8, ptr addrspace(1) %k_cache, i64 %soff4
  %q4kd = getelementptr inbounds i8, ptr addrspace(1) %k_cache, i64 %doff4
  %q4kv = load i16, ptr addrspace(1) %q4ks, align 2
  store i16 %q4kv, ptr addrspace(1) %q4kd, align 2
  %q4vs = getelementptr inbounds i8, ptr addrspace(1) %v_cache, i64 %soff4
  %q4vd = getelementptr inbounds i8, ptr addrspace(1) %v_cache, i64 %doff4
  %q4vv = load i16, ptr addrspace(1) %q4vs, align 2
  store i16 %q4vv, ptr addrspace(1) %q4vd, align 2
  br i1 %is_t16, label %cp_sc4, label %knext

cp_sc4:
  %ssc40 = shl i64 %ss64, 4
  %ssc4  = or i64 %ssc40, %tid64
  %dsc40 = shl i64 %ds64, 4
  %dsc4  = or i64 %dsc40, %tid64
  %pks4s = getelementptr inbounds half, ptr addrspace(1) %ksc_c, i64 %ssc4
  %pks4d = getelementptr inbounds half, ptr addrspace(1) %ksc_c, i64 %dsc4
  %ks4v  = load half, ptr addrspace(1) %pks4s, align 2
  store half %ks4v, ptr addrspace(1) %pks4d, align 2
  %pvs4s = getelementptr inbounds half, ptr addrspace(1) %vsc_c, i64 %ssc4
  %pvs4d = getelementptr inbounds half, ptr addrspace(1) %vsc_c, i64 %dsc4
  %vs4v  = load half, ptr addrspace(1) %pvs4s, align 2
  store half %vs4v, ptr addrspace(1) %pvs4d, align 2
  br label %knext

cp_f16:
  %pks = getelementptr inbounds half, ptr addrspace(1) %k_cache, i64 %soff
  %pkd = getelementptr inbounds half, ptr addrspace(1) %k_cache, i64 %doff
  %kv4 = load <4 x half>, ptr addrspace(1) %pks, align 8
  store <4 x half> %kv4, ptr addrspace(1) %pkd, align 8
  %pvs = getelementptr inbounds half, ptr addrspace(1) %v_cache, i64 %soff
  %pvd = getelementptr inbounds half, ptr addrspace(1) %v_cache, i64 %doff
  %vv4 = load <4 x half>, ptr addrspace(1) %pvs, align 8
  store <4 x half> %vv4, ptr addrspace(1) %pvd, align 8
  br label %knext

cp_q8:
  %qks = getelementptr inbounds i8, ptr addrspace(1) %k_cache, i64 %soff
  %qkd = getelementptr inbounds i8, ptr addrspace(1) %k_cache, i64 %doff
  %qk4 = load <4 x i8>, ptr addrspace(1) %qks, align 4
  store <4 x i8> %qk4, ptr addrspace(1) %qkd, align 4
  %qvs = getelementptr inbounds i8, ptr addrspace(1) %v_cache, i64 %soff
  %qvd = getelementptr inbounds i8, ptr addrspace(1) %v_cache, i64 %doff
  %qv4 = load <4 x i8>, ptr addrspace(1) %qvs, align 4
  store <4 x i8> %qv4, ptr addrspace(1) %qvd, align 4
  br i1 %is_t2, label %cp_sc, label %knext

cp_sc:
  %ssc0 = shl i64 %ss64, 1
  %ssc  = or i64 %ssc0, %tid64
  %dsc0 = shl i64 %ds64, 1
  %dsc  = or i64 %dsc0, %tid64
  %pkss = getelementptr inbounds half, ptr addrspace(1) %k_sc, i64 %ssc
  %pksd = getelementptr inbounds half, ptr addrspace(1) %k_sc, i64 %dsc
  %ksv  = load half, ptr addrspace(1) %pkss, align 2
  store half %ksv, ptr addrspace(1) %pksd, align 2
  %pvss = getelementptr inbounds half, ptr addrspace(1) %v_sc, i64 %ssc
  %pvsd = getelementptr inbounds half, ptr addrspace(1) %v_sc, i64 %dsc
  %vsv  = load half, ptr addrspace(1) %pvss, align 2
  store half %vsv, ptr addrspace(1) %pvsd, align 2
  br label %knext

knext:
  %kn = add i32 %k, 1
  br label %kloop

exit:
  ret void
}

; ---------- 66. Track A6b: BF16 Residual Stream res_hc for Prefill Layers 1..39 (-5.23 GB VRAM traffic!) ----------
; Convert res_hc F32 -> BF16 (Grid = B * 8192 / 4, WG = 256 -> 1 launch on Layer 1 entry, ~0.25 ms!)
define amdgpu_kernel void @res_f32_to_bf16_w32(
    ptr addrspace(1) noalias readonly %src_f32,
    ptr addrspace(1) noalias writeonly %dst_bf16,
    i32 %n_vec4) #2 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %g256 = shl i32 %gid, 8
  %idx = add i32 %g256, %tid
  %ok  = icmp ult i32 %idx, %n_vec4
  br i1 %ok, label %work, label %exit
work:
  %i64 = zext i32 %idx to i64
  %i4  = shl i64 %i64, 2
  %ps  = getelementptr inbounds float, ptr addrspace(1) %src_f32, i64 %i4
  %pd  = getelementptr inbounds i16,   ptr addrspace(1) %dst_bf16, i64 %i4
  %v4  = load <4 x float>, ptr addrspace(1) %ps, align 16
  %bf4 = call <4 x i16> @f32x4_to_bf16x4(<4 x float> %v4)
  store <4 x i16> %bf4, ptr addrspace(1) %pd, align 8
  br label %exit
exit:
  ret void
}

; Combine ONLY the last token (b = B-1) from BF16 res_hc_bf16 + F32 cur_last -> F32 res_last (Grid = 2048, WG = 256)
define amdgpu_kernel void @hc_comb_bf16_to_f32_one_w32(
    ptr addrspace(1) noalias readonly %res_bf16_last, ; [4, 2048] BF16
    ptr addrspace(1) noalias readonly %cur_last,      ; [2048] F32
    ptr addrspace(1) noalias readonly %inj_last,      ; [4] F32
    ptr addrspace(1) noalias writeonly %res_f32_out) #2 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %g256 = shl i32 %gid, 8
  %i   = add i32 %g256, %tid
  %i64 = zext i32 %i to i64
  %pc  = getelementptr inbounds float, ptr addrspace(1) %cur_last, i64 %i64
  %cv  = load float, ptr addrspace(1) %pc, align 4
  %pi0 = getelementptr inbounds float, ptr addrspace(1) %inj_last, i64 0
  %pi1 = getelementptr inbounds float, ptr addrspace(1) %inj_last, i64 1
  %pi2 = getelementptr inbounds float, ptr addrspace(1) %inj_last, i64 2
  %pi3 = getelementptr inbounds float, ptr addrspace(1) %inj_last, i64 3
  %j0  = load float, ptr addrspace(1) %pi0, align 4
  %j1  = load float, ptr addrspace(1) %pi1, align 4
  %j2  = load float, ptr addrspace(1) %pi2, align 4
  %j3  = load float, ptr addrspace(1) %pi3, align 4
  %s0  = call float @sigmoid_f32(float %j0)
  %s1  = call float @sigmoid_f32(float %j1)
  %s2  = call float @sigmoid_f32(float %j2)
  %s3  = call float @sigmoid_f32(float %j3)
  %w0  = fmul float %s0, 2.0
  %w1  = fmul float %s1, 2.0
  %w2  = fmul float %s2, 2.0
  %w3  = fmul float %s3, 2.0

  %pr0 = getelementptr inbounds i16, ptr addrspace(1) %res_bf16_last, i64 %i64
  %pr1 = getelementptr inbounds i16, ptr addrspace(1) %pr0, i64 2048
  %pr2 = getelementptr inbounds i16, ptr addrspace(1) %pr0, i64 4096
  %pr3 = getelementptr inbounds i16, ptr addrspace(1) %pr0, i64 6144
  %b0  = load i16, ptr addrspace(1) %pr0, align 2
  %b1  = load i16, ptr addrspace(1) %pr1, align 2
  %b2  = load i16, ptr addrspace(1) %pr2, align 2
  %b3  = load i16, ptr addrspace(1) %pr3, align 2
  %u0  = zext i16 %b0 to i32
  %u1  = zext i16 %b1 to i32
  %u2  = zext i16 %b2 to i32
  %u3  = zext i16 %b3 to i32
  %sh0 = shl i32 %u0, 16
  %sh1 = shl i32 %u1, 16
  %sh2 = shl i32 %u2, 16
  %sh3 = shl i32 %u3, 16
  %f0  = bitcast i32 %sh0 to float
  %f1  = bitcast i32 %sh1 to float
  %f2  = bitcast i32 %sh2 to float
  %f3  = bitcast i32 %sh3 to float
  %o0  = call float @llvm.fma.f32(float %cv, float %w0, float %f0)
  %o1  = call float @llvm.fma.f32(float %cv, float %w1, float %f1)
  %o2  = call float @llvm.fma.f32(float %cv, float %w2, float %f2)
  %o3  = call float @llvm.fma.f32(float %cv, float %w3, float %f3)
  %po0 = getelementptr inbounds float, ptr addrspace(1) %res_f32_out, i64 %i64
  %po1 = getelementptr inbounds float, ptr addrspace(1) %po0, i64 2048
  %po2 = getelementptr inbounds float, ptr addrspace(1) %po0, i64 4096
  %po3 = getelementptr inbounds float, ptr addrspace(1) %po0, i64 6144
  store float %o0, ptr addrspace(1) %po0, align 4
  store float %o1, ptr addrspace(1) %po1, align 4
  store float %o2, ptr addrspace(1) %po2, align 4
  store float %o3, ptr addrspace(1) %po3, align 4
  ret void
}

; Exp P2b: Fused 4-Stream Single-WG Register-Resident BF16-Residual HC Combine + RMSNorm + Vectorized Q8 Quantize!
; Reads cur_all[b] ONCE instead of 4x (-3.0 GB/chunk), ZERO lds_hc_x (128 B LDS total!), <4 x i8> align 4 stores!
; Grid: B * 256, WG: 256 (8 Wave32s; each thread holds 2x<4 x float> in registers, 8 lanes = 1 exact Q8_0 block!)
@lds_hc_red = internal addrspace(3) global [4 x [8 x float]] undef, align 16

define internal void @q8_quant4_subwave(
    <4 x float> %yv,
    ptr addrspace(1) %pio,
    ptr addrspace(1) %pso,
    i1 %is_sub0) alwaysinline {
entry:
  %y0  = extractelement <4 x float> %yv, i32 0
  %y1  = extractelement <4 x float> %yv, i32 1
  %y2  = extractelement <4 x float> %yv, i32 2
  %y3  = extractelement <4 x float> %yv, i32 3
  %a0  = call float @llvm.fabs.f32(float %y0)
  %a1  = call float @llvm.fabs.f32(float %y1)
  %a2  = call float @llvm.fabs.f32(float %y2)
  %a3  = call float @llvm.fabs.f32(float %y3)
  %m01 = call float @llvm.maxnum.f32(float %a0, float %a1)
  %m23 = call float @llvm.maxnum.f32(float %a2, float %a3)
  %ml  = call float @llvm.maxnum.f32(float %m01, float %m23)
  %x1  = call float @w32_xor(float %ml, i32 1055)
  %v1  = call float @llvm.maxnum.f32(float %ml, float %x1)
  %x2  = call float @w32_xor(float %v1, i32 2079)
  %v2  = call float @llvm.maxnum.f32(float %v1, float %x2)
  %x4  = call float @w32_xor(float %v2, i32 4127)
  %amx = call float @llvm.maxnum.f32(float %v2, float %x4)

  %sc   = fmul float %amx, 0x3F80204080000000 ; exact FP32 (1.0f / 127.0f)
  %gt0  = fcmp ogt float %amx, 0.0
  %rcp  = call float @llvm.amdgcn.rcp.f32(float %amx)
  %isc  = fmul float 127.0, %rcp
  %iscl = select i1 %gt0, float %isc, float 0.0
  %q0   = call i8 @f32_to_q8_elem(float %y0, float %iscl)
  %q1   = call i8 @f32_to_q8_elem(float %y1, float %iscl)
  %q2   = call i8 @f32_to_q8_elem(float %y2, float %iscl)
  %q3   = call i8 @f32_to_q8_elem(float %y3, float %iscl)
  %qv0  = insertelement <4 x i8> undef, i8 %q0, i32 0
  %qv1  = insertelement <4 x i8> %qv0,  i8 %q1, i32 1
  %qv2  = insertelement <4 x i8> %qv1,  i8 %q2, i32 2
  %qv3  = insertelement <4 x i8> %qv2,  i8 %q3, i32 3
  store <4 x i8> %qv3, ptr addrspace(1) %pio, align 4
  br i1 %is_sub0, label %wr_sc, label %done
wr_sc:
  store float %sc, ptr addrspace(1) %pso, align 4
  br label %done
done:
  ret void
}

define amdgpu_kernel void @hc_combine_norm_q8_bf16_w32(
    ptr addrspace(1) %res_bf16_all,               ; [B, 4, 2048] BF16 (in-out)
    ptr addrspace(1) noalias readonly %cur_all,   ; [B, 2048] F32
    ptr addrspace(1) noalias readonly %lo_inj_all,; [B, down_N] F32
    ptr addrspace(1) noalias readonly %w_norm,    ; [4, 2048] F32
    ptr addrspace(1) noalias writeonly %out_i8_all,; [B, 8192] i8
    ptr addrspace(1) noalias writeonly %out_sc_all,; [B, 256] F32
    i32 %down_N,
    float %eps) #2 {
entry:
  %tid     = call i32 @llvm.amdgcn.workitem.id.x() ; 0..255
  %b       = call i32 @llvm.amdgcn.workgroup.id.x(); 0..(B-1)
  %wave    = lshr i32 %tid, 5                      ; 0..7
  %lane    = and i32 %tid, 31
  %subl    = and i32 %tid, 7
  %is_l0   = icmp eq i32 %lane, 0
  %is_sub0 = icmp eq i32 %subl, 0
  %blk_lo  = lshr i32 %tid, 3                      ; 0..31
  %blk_hi  = add i32 %blk_lo, 32                   ; 32..63
  %i0      = shl i32 %tid, 2                       ; 0, 4, ..., 1020
  %i1      = add i32 %i0, 1024                     ; 1024, ..., 2044
  %i0_64   = zext i32 %i0 to i64
  %i1_64   = zext i32 %i1 to i64

  %b64     = zext i32 %b to i64
  %b8k     = shl i64 %b64, 13
  %b2k     = shl i64 %b64, 11
  %b256    = shl i64 %b64, 8
  %dn64    = zext i32 %down_N to i64
  %io0     = mul i64 %b64, %dn64
  %io_base = add i64 %io0, 256

  %res_bf  = getelementptr inbounds i16,   ptr addrspace(1) %res_bf16_all, i64 %b8k
  %cur     = getelementptr inbounds float, ptr addrspace(1) %cur_all,      i64 %b2k
  %out_i8  = getelementptr inbounds i8,    ptr addrspace(1) %out_i8_all,   i64 %b8k
  %out_sc  = getelementptr inbounds float, ptr addrspace(1) %out_sc_all,   i64 %b256

  ; Load cur[b, 0..2047] ONCE into registers (reused across all 4 streams!)
  %pc0 = getelementptr inbounds float, ptr addrspace(1) %cur, i64 %i0_64
  %pc1 = getelementptr inbounds float, ptr addrspace(1) %cur, i64 %i1_64
  %c0  = load <4 x float>, ptr addrspace(1) %pc0, align 16
  %c1  = load <4 x float>, ptr addrspace(1) %pc1, align 16
  br label %s_loop

s_loop:
  %s  = phi i32 [ 0, %entry ], [ %s_n, %s_quant ]
  %cs = icmp ult i32 %s, 4
  br i1 %cs, label %s_body, label %exit

s_body:
  %s64  = zext i32 %s to i64
  %ioff = add i64 %io_base, %s64
  %pinj = getelementptr inbounds float, ptr addrspace(1) %lo_inj_all, i64 %ioff
  %inj  = load float, ptr addrspace(1) %pinj, align 4
  %sg   = call float @sigmoid_f32(float %inj)
  %w_sc = fmul float %sg, 2.0
  %wv0  = insertelement <4 x float> undef, float %w_sc, i32 0
  %wv   = shufflevector <4 x float> %wv0, <4 x float> undef, <4 x i32> zeroinitializer

  %base64 = shl i64 %s64, 11
  %idx0   = add i64 %base64, %i0_64
  %idx1   = add i64 %base64, %i1_64
  %px0    = getelementptr inbounds i16, ptr addrspace(1) %res_bf, i64 %idx0
  %px1    = getelementptr inbounds i16, ptr addrspace(1) %res_bf, i64 %idx1
  %br0    = load <4 x i16>, ptr addrspace(1) %px0, align 8
  %br1    = load <4 x i16>, ptr addrspace(1) %px1, align 8
  %vr0    = call <4 x float> @bf16x4_to_f32x4(<4 x i16> %br0)
  %vr1    = call <4 x float> @bf16x4_to_f32x4(<4 x i16> %br1)
  %vp0    = fmul <4 x float> %c0, %wv
  %vp1    = fmul <4 x float> %c1, %wv
  %v0     = fadd <4 x float> %vr0, %vp0
  %v1     = fadd <4 x float> %vr1, %vp1
  %bo0    = call <4 x i16> @f32x4_to_bf16x4(<4 x float> %v0)
  %bo1    = call <4 x i16> @f32x4_to_bf16x4(<4 x float> %v1)
  store <4 x i16> %bo0, ptr addrspace(1) %px0, align 8
  store <4 x i16> %bo1, ptr addrspace(1) %px1, align 8

  %ss0  = call float @dot4_f32(<4 x float> %v0, <4 x float> %v0)
  %ss1  = call float @dot4_f32(<4 x float> %v1, <4 x float> %v1)
  %ss   = fadd float %ss0, %ss1
  %wsum = call float @w32_sum(float %ss)
  br i1 %is_l0, label %wr_lds, label %sync_lds

wr_lds:
  %pl = getelementptr inbounds [4 x [8 x float]], ptr addrspace(3) @lds_hc_red, i32 0, i32 %s, i32 %wave
  store float %wsum, ptr addrspace(3) %pl, align 4
  br label %sync_lds

sync_lds:
  call void @wg_barrier()
  %p0l = getelementptr inbounds [4 x [8 x float]], ptr addrspace(3) @lds_hc_red, i32 0, i32 %s, i32 0
  %p1l = getelementptr inbounds [4 x [8 x float]], ptr addrspace(3) @lds_hc_red, i32 0, i32 %s, i32 1
  %p2l = getelementptr inbounds [4 x [8 x float]], ptr addrspace(3) @lds_hc_red, i32 0, i32 %s, i32 2
  %p3l = getelementptr inbounds [4 x [8 x float]], ptr addrspace(3) @lds_hc_red, i32 0, i32 %s, i32 3
  %p4l = getelementptr inbounds [4 x [8 x float]], ptr addrspace(3) @lds_hc_red, i32 0, i32 %s, i32 4
  %p5l = getelementptr inbounds [4 x [8 x float]], ptr addrspace(3) @lds_hc_red, i32 0, i32 %s, i32 5
  %p6l = getelementptr inbounds [4 x [8 x float]], ptr addrspace(3) @lds_hc_red, i32 0, i32 %s, i32 6
  %p7l = getelementptr inbounds [4 x [8 x float]], ptr addrspace(3) @lds_hc_red, i32 0, i32 %s, i32 7
  %v0l = load float, ptr addrspace(3) %p0l, align 4
  %v1l = load float, ptr addrspace(3) %p1l, align 4
  %v2l = load float, ptr addrspace(3) %p2l, align 4
  %v3l = load float, ptr addrspace(3) %p3l, align 4
  %v4l = load float, ptr addrspace(3) %p4l, align 4
  %v5l = load float, ptr addrspace(3) %p5l, align 4
  %v6l = load float, ptr addrspace(3) %p6l, align 4
  %v7l = load float, ptr addrspace(3) %p7l, align 4
  %s01 = fadd float %v0l, %v1l
  %s23 = fadd float %v2l, %v3l
  %s45 = fadd float %v4l, %v5l
  %s67 = fadd float %v6l, %v7l
  %sa  = fadd float %s01, %s23
  %sb  = fadd float %s45, %s67
  %tot = fadd float %sa, %sb
  %mn  = fmul float %tot, 0x3F40000000000000
  %me  = fadd float %mn, %eps
  %sq  = call float @llvm.sqrt.f32(float %me)
  %inv = call float @llvm.amdgcn.rcp.f32(float %sq)
  %iv0 = insertelement <4 x float> undef, float %inv, i32 0
  %ivs = shufflevector <4 x float> %iv0, <4 x float> undef, <4 x i32> zeroinitializer

  %pw0 = getelementptr inbounds float, ptr addrspace(1) %w_norm, i64 %idx0
  %pw1 = getelementptr inbounds float, ptr addrspace(1) %w_norm, i64 %idx1
  %wn0 = load <4 x float>, ptr addrspace(1) %pw0, align 16
  %wn1 = load <4 x float>, ptr addrspace(1) %pw1, align 16
  %nx0 = fmul <4 x float> %v0, %ivs
  %nx1 = fmul <4 x float> %v1, %ivs
  %yv0 = fmul <4 x float> %nx0, %wn0
  %yv1 = fmul <4 x float> %nx1, %wn1
  br label %s_quant

s_quant:
  %s64_blk = shl i32 %s, 6
  %b_lo    = add i32 %s64_blk, %blk_lo
  %b_hi    = add i32 %s64_blk, %blk_hi
  %b_lo64  = zext i32 %b_lo to i64
  %b_hi64  = zext i32 %b_hi to i64
  %pio0    = getelementptr inbounds i8,    ptr addrspace(1) %out_i8, i64 %idx0
  %pio1    = getelementptr inbounds i8,    ptr addrspace(1) %out_i8, i64 %idx1
  %pso0    = getelementptr inbounds float, ptr addrspace(1) %out_sc, i64 %b_lo64
  %pso1    = getelementptr inbounds float, ptr addrspace(1) %out_sc, i64 %b_hi64
  call void @q8_quant4_subwave(<4 x float> %yv0, ptr addrspace(1) %pio0, ptr addrspace(1) %pso0, i1 %is_sub0)
  call void @q8_quant4_subwave(<4 x float> %yv1, ptr addrspace(1) %pio1, ptr addrspace(1) %pso1, i1 %is_sub0)
  %s_n = add i32 %s, 1
  br label %s_loop

exit:
  ret void
}

; ---------- 59. Track A9: Fused GDN Output RMSNorm * sigmoid(z) + Q8_0 Quantize (saves 2.0 GB/chunk!) ----------
; Grid: B * 32 * 32, WG: 32 (1 Wave32 = 128 elems = 4 Q8_0 blocks of 32 elems = 8 lanes/block!)
define internal i8 @f32_to_q8_elem(float %v, float %iscl) alwaysinline {
  %qf0  = fmul float %v, %iscl
  %qfr  = call float @llvm.rint.f32(float %qf0)
  %qcl1 = call float @llvm.minnum.f32(float %qfr, float 127.0)
  %qcl2 = call float @llvm.maxnum.f32(float %qcl1, float -127.0)
  %qi32 = fptosi float %qcl2 to i32
  %qi8  = trunc i32 %qi32 to i8
  ret i8 %qi8
}

define amdgpu_kernel void @gdn_norm_gate_q8_batch_w32(
    ptr addrspace(1) %gdn_out_all, ; [B, 4096]
    ptr addrspace(1) noalias readonly %qkvz,        ; [B, 12288] (z at +8192)
    ptr addrspace(1) noalias readonly %w_norm,      ; [128]
    ptr addrspace(1) noalias writeonly %out_i8_all, ; [B, 4096] i8
    ptr addrspace(1) noalias writeonly %out_sc_all, ; [B, 128] F32
    float %eps) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x() ; 0..(B*32-1)
  %b    = lshr i32 %gid, 5
  %h    = and i32 %gid, 31
  %l4   = shl i32 %lane, 2
  %h128 = shl i32 %h, 7
  %hl   = add i32 %h128, %l4
  %hl64 = zext i32 %hl to i64
  %b64  = zext i32 %b to i64
  %b4k  = shl i64 %b64, 12
  %b12k = mul i64 %b64, 12288
  %ooff = add i64 %b4k, %hl64
  %z0   = add i64 %b12k, 8192
  %zoff = add i64 %z0, %hl64
  %l4_64 = zext i32 %l4 to i64

  %po = getelementptr inbounds float, ptr addrspace(1) %gdn_out_all, i64 %ooff
  %pz = getelementptr inbounds float, ptr addrspace(1) %qkvz, i64 %zoff
  %pw = getelementptr inbounds float, ptr addrspace(1) %w_norm, i64 %l4_64
  %ov = load <4 x float>, ptr addrspace(1) %po, align 16
  %zv = load <4 x float>, ptr addrspace(1) %pz, align 16
  %wv = load <4 x float>, ptr addrspace(1) %pw, align 16

  %sl  = call float @dot4_f32(<4 x float> %ov, <4 x float> %ov)
  %tot = call float @w32_sum(float %sl)
  %mn  = fmul float %tot, 0x3F80000000000000
  %me  = fadd float %mn, %eps
  %sq  = call float @llvm.sqrt.f32(float %me)
  %inv = call float @llvm.amdgcn.rcp.f32(float %sq)

  %ze0 = extractelement <4 x float> %zv, i32 0
  %ze1 = extractelement <4 x float> %zv, i32 1
  %ze2 = extractelement <4 x float> %zv, i32 2
  %ze3 = extractelement <4 x float> %zv, i32 3
  %g0  = call float @sigmoid_f32(float %ze0)
  %g1  = call float @sigmoid_f32(float %ze1)
  %g2  = call float @sigmoid_f32(float %ze2)
  %g3  = call float @sigmoid_f32(float %ze3)
  %gv0 = insertelement <4 x float> undef, float %g0, i32 0
  %gv1 = insertelement <4 x float> %gv0,  float %g1, i32 1
  %gv2 = insertelement <4 x float> %gv1,  float %g2, i32 2
  %gv3 = insertelement <4 x float> %gv2,  float %g3, i32 3

  %iv0 = insertelement <4 x float> undef, float %inv, i32 0
  %ivs = shufflevector <4 x float> %iv0, <4 x float> undef, <4 x i32> zeroinitializer
  %n1  = fmul <4 x float> %ov, %ivs
  %n2  = fmul <4 x float> %n1, %wv
  %n3  = fmul <4 x float> %n2, %gv3
  %is_f32 = icmp eq ptr addrspace(1) %out_i8_all, null
  br i1 %is_f32, label %ng_f32, label %ng_chk16
ng_f32:
  store <4 x float> %n3, ptr addrspace(1) %po, align 16
  ret void
ng_chk16:
  %is_f16 = icmp eq ptr addrspace(1) %out_sc_all, null
  br i1 %is_f16, label %ng_f16, label %ng_q8
ng_f16:
  %n3h = fptrunc <4 x float> %n3 to <4 x half>
  %poh = getelementptr inbounds half, ptr addrspace(1) %out_i8_all, i64 %ooff
  store <4 x half> %n3h, ptr addrspace(1) %poh, align 8
  ret void
ng_q8:

  ; Sub-wave 8-lane max (each 8 lanes x 4 floats = 1 exact Q8_0 block of 32 floats!)
  %y0  = extractelement <4 x float> %n3, i32 0
  %y1  = extractelement <4 x float> %n3, i32 1
  %y2  = extractelement <4 x float> %n3, i32 2
  %y3  = extractelement <4 x float> %n3, i32 3
  %a0  = call float @llvm.fabs.f32(float %y0)
  %a1  = call float @llvm.fabs.f32(float %y1)
  %a2  = call float @llvm.fabs.f32(float %y2)
  %a3  = call float @llvm.fabs.f32(float %y3)
  %m01 = call float @llvm.maxnum.f32(float %a0, float %a1)
  %m23 = call float @llvm.maxnum.f32(float %a2, float %a3)
  %ml  = call float @llvm.maxnum.f32(float %m01, float %m23)
  %x1  = call float @w32_xor(float %ml, i32 1055)
  %v1  = call float @llvm.maxnum.f32(float %ml, float %x1)
  %x2  = call float @w32_xor(float %v1, i32 2079)
  %v2  = call float @llvm.maxnum.f32(float %v1, float %x2)
  %x4  = call float @w32_xor(float %v2, i32 4127)
  %amx = call float @llvm.maxnum.f32(float %v2, float %x4)

  %sc   = fmul float %amx, 0x3F80204080000000
  %gt0  = fcmp ogt float %amx, 0.0
  %rcp  = call float @llvm.amdgcn.rcp.f32(float %amx)
  %isc  = fmul float 127.0, %rcp
  %iscl = select i1 %gt0, float %isc, float 0.0
  %q0   = call i8 @f32_to_q8_elem(float %y0, float %iscl)
  %q1   = call i8 @f32_to_q8_elem(float %y1, float %iscl)
  %q2   = call i8 @f32_to_q8_elem(float %y2, float %iscl)
  %q3   = call i8 @f32_to_q8_elem(float %y3, float %iscl)
  %qv0  = insertelement <4 x i8> undef, i8 %q0, i32 0
  %qv1  = insertelement <4 x i8> %qv0,  i8 %q1, i32 1
  %qv2  = insertelement <4 x i8> %qv1,  i8 %q2, i32 2
  %qv3  = insertelement <4 x i8> %qv2,  i8 %q3, i32 3
  %pio  = getelementptr inbounds i8, ptr addrspace(1) %out_i8_all, i64 %ooff
  store <4 x i8> %qv3, ptr addrspace(1) %pio, align 4

  %subl = and i32 %lane, 7
  %is0  = icmp eq i32 %subl, 0
  br i1 %is0, label %wr_sc, label %done
wr_sc:
  %sb   = lshr i32 %lane, 3      ; 0..3
  %gid4 = shl i32 %gid, 2
  %blk  = add i32 %gid4, %sb
  %blk64 = zext i32 %blk to i64
  %pso  = getelementptr inbounds float, ptr addrspace(1) %out_sc_all, i64 %blk64
  store float %sc, ptr addrspace(1) %pso, align 4
  br label %done
done:
  ret void
}

; ---------- 60. Track A9: Fused SwiGLU + Q8_0 Quantize (Shared Expert Down, saves sh_mid round-trip!) ----------
; Grid: (tot_elems / 32) * 32, WG: 32 (1 Wave32 = 1 Q8_0 block of 32 elements!)
define amdgpu_kernel void @swiglu_quant_q8_w32(
    ptr addrspace(1) readonly %gate_in,
    ptr addrspace(1) noalias readonly %up_in,
    ptr addrspace(1) writeonly %out_i8,
    ptr addrspace(1) writeonly %out_sc) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %blk  = call i32 @llvm.amdgcn.workgroup.id.x()
  %b32  = shl i32 %blk, 5
  %idx  = add i32 %b32, %lane
  %i64  = zext i32 %idx to i64
  %pg   = getelementptr inbounds float, ptr addrspace(1) %gate_in, i64 %i64
  %pu   = getelementptr inbounds float, ptr addrspace(1) %up_in,   i64 %i64
  %g    = load float, ptr addrspace(1) %pg, align 4
  %u    = load float, ptr addrspace(1) %pu, align 4
  %sg   = call float @silu_f32(float %g)
  %y    = fmul float %sg, %u
  %pi_i = ptrtoint ptr addrspace(1) %out_i8 to i64
  %ps_i = ptrtoint ptr addrspace(1) %out_sc to i64
  %is_f32 = icmp eq i64 %ps_i, %pi_i
  br i1 %is_f32, label %sw_f32, label %sw_chk16
sw_f32:
  %pf   = getelementptr inbounds float, ptr addrspace(1) %out_i8, i64 %i64
  store float %y, ptr addrspace(1) %pf, align 4
  ret void
sw_chk16:
  %is_f16 = icmp eq ptr addrspace(1) %out_sc, null
  br i1 %is_f16, label %sw_f16, label %sw_q8
sw_f16:
  %yh   = fptrunc float %y to half
  %ph   = getelementptr inbounds half, ptr addrspace(1) %out_i8, i64 %i64
  store half %yh, ptr addrspace(1) %ph, align 2
  ret void
sw_q8:
  %av   = call float @llvm.fabs.f32(float %y)
  %amx  = call float @w32_max(float %av)
  %sc   = fmul float %amx, 0x3F80204080000000
  %gt0  = fcmp ogt float %amx, 0.0
  %rcp  = call float @llvm.amdgcn.rcp.f32(float %amx)
  %isc  = fmul float 127.0, %rcp
  %iscl = select i1 %gt0, float %isc, float 0.0
  %qi8  = call i8 @f32_to_q8_elem(float %y, float %iscl)
  %pio  = getelementptr inbounds i8, ptr addrspace(1) %out_i8, i64 %i64
  store i8 %qi8, ptr addrspace(1) %pio, align 1
  %is0  = icmp eq i32 %lane, 0
  br i1 %is0, label %wr_sc, label %done
wr_sc:
  %blk64 = zext i32 %blk to i64
  %pso   = getelementptr inbounds float, ptr addrspace(1) %out_sc, i64 %blk64
  store float %sc, ptr addrspace(1) %pso, align 4
  br label %done
done:
  ret void
}

; ---------- 61. Track A11b: BF16 MoE Down Reduce + FWHT + Shared Expert (halves 10.7 GB exp_down_rot BW!) ----------
; (moe_reduce_fwht_shexp_bf16_w32 merged into moe_reduce_fwht_shexp_w32 via is_bf16=1)

; ============================================================================
; Track C2/C3/C4: Multi-Session Continuous-Batched GPU Kernels (S=2..8, 0 SDMA swaps!)
; cb_meta[192] i32 UMA descriptor:
;   [0..63]    tok_sess[b]      | [64..127]  tok_pos[b]
;   [128..135] sess_id[a]       | [136..143] sess_tok_off[a] | [144..151] sess_B[a]
;   [152..159] sess_gdn_slot[a] | [160..167] sess_ple_slot[a]
; ============================================================================

; ---------- C4: Multi-Session Batched blk.1 PLE 9-Slot Ring Conv1D (Grid = S*8192, WG = 256) ----------
; (ple_blk1_conv_ring_cbatch_w32 merged into unified kernel)

; ---------- C3a: Multi-Session Batched GDN Conv1D Ring (Grid = S*8192, WG = 256) ----------
; (gdn_conv_ring_cbatch_w32 merged into unified kernel)

; (gdn_delta_ring_cbatch_w32 & qsa_qk_norm_rope_cbatch_w32 merged into gdn_delta_ring_w32 & qsa_qk_norm_rope_w32!)

; ---------- C2b + Exp M3: Unified Single-Session & Multi-Session GQA-8 Shared-FP16-LDS Tile-8 Paged Attention ----------
define amdgpu_kernel void @qsa_gqa_attn_w32(
    ptr addrspace(1) noalias readonly %q_in_all,
    ptr addrspace(1) noalias readonly %gate_in_all,
    ptr addrspace(1) noalias readonly %k_cache,
    ptr addrspace(1) noalias readonly %v_cache,
    ptr addrspace(1) noalias readonly %k_sc,
    ptr addrspace(1) noalias readonly %v_sc,
    ptr addrspace(1) noalias readonly %all_page_tables,
    ptr addrspace(1) noalias writeonly %attn_out_all,
    ptr addrspace(1) noalias readonly %cb_meta,
    i32 %max_pages_or_bsl,
    i32 %branch_split) #2 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x() ; 0..255
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x(); 0..(B_tot*2 - 1)
  %wave  = lshr i32 %tid, 5                      ; 0..7 (8 GQA Q-heads!)
  %lane  = and i32 %tid, 31
  %b     = lshr i32 %gid, 1
  %kvh   = and i32 %gid, 1
  %kvh8  = shl i32 %kvh, 3
  %h     = add i32 %kvh8, %wave                  ; 0..15
  %b64   = zext i32 %b to i64
  %is_cb = icmp ne ptr addrspace(1) %cb_meta, null
  br i1 %is_cb, label %ld_cb, label %ld_single

ld_cb:
  %i_si  = add i64 %b64, 256
  %i_po  = add i64 %b64, 768
  %psid  = getelementptr inbounds i32, ptr addrspace(1) %cb_meta, i64 %i_si
  %ppos  = getelementptr inbounds i32, ptr addrspace(1) %cb_meta, i64 %i_po
  %sid_c = load i32, ptr addrspace(1) %psid, align 4
  %pos_c = load i32, ptr addrspace(1) %ppos, align 4
  %sl_c  = add i32 %pos_c, 1
  %sid64 = zext i32 %sid_c to i64
  %mp64  = zext i32 %max_pages_or_bsl to i64
  %pt_o  = mul i64 %sid64, %mp64
  %pt_c  = getelementptr inbounds i32, ptr addrspace(1) %all_page_tables, i64 %pt_o
  br label %meta_ok

ld_single:
  %sl_s  = add i32 %max_pages_or_bsl, %b
  br label %meta_ok

meta_ok:
  %page_table = phi ptr addrspace(1) [ %pt_c, %ld_cb ], [ %all_page_tables, %ld_single ]
  %seq_len    = phi i32 [ %sl_c, %ld_cb ], [ %sl_s, %ld_single ]
  %bsl_eff    = phi i32 [ %sl_c, %ld_cb ], [ %max_pages_or_bsl, %ld_single ]
  %b_eff      = phi i32 [ 0, %ld_cb ], [ %b, %ld_single ]
  %bs_eff     = phi i32 [ 0, %ld_cb ], [ %branch_split, %ld_single ]
  %no_bs      = icmp eq i32 %bs_eff, 0

  %b4k   = shl i64 %b64, 12
  %q_in     = getelementptr inbounds float, ptr addrspace(1) %q_in_all, i64 %b4k
  %gate_in  = getelementptr inbounds float, ptr addrspace(1) %gate_in_all, i64 %b4k
  %attn_out = getelementptr inbounds float, ptr addrspace(1) %attn_out_all, i64 %b4k
  %h64   = zext i32 %h to i64
  %h256  = shl i64 %h64, 8
  %l8    = shl i32 %lane, 3
  %l8_64 = zext i32 %l8 to i64
  %q_off = add i64 %h256, %l8_64

  %pq0   = getelementptr inbounds float, ptr addrspace(1) %q_in, i64 %q_off
  %pq1   = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 4
  %qv0   = load <4 x float>, ptr addrspace(1) %pq0, align 16
  %qv1   = load <4 x float>, ptr addrspace(1) %pq1, align 16

  %kvh64  = zext i32 %kvh to i64
  %kvh256 = shl i64 %kvh64, 8
  %lk_w   = getelementptr inbounds [16 x [256 x half]], ptr addrspace(3) @gqa8_k_lds, i32 0, i32 %wave, i32 %l8
  %lv_w   = getelementptr inbounds [16 x [256 x half]], ptr addrspace(3) @gqa8_v_lds, i32 0, i32 %wave, i32 %l8
  br label %tb_loop

tb_loop:
  %tb  = phi i32 [ 0, %meta_ok ], [ %tb_n, %tb_next ]
  %o0  = phi <4 x float> [ zeroinitializer, %meta_ok ], [ %n0, %tb_next ]
  %o1  = phi <4 x float> [ zeroinitializer, %meta_ok ], [ %n1, %tb_next ]
  %m   = phi float [ 0xFFF0000000000000, %meta_ok ], [ %nm, %tb_next ]
  %l   = phi float [ 0.0, %meta_ok ], [ %nl, %tb_next ]
  %ctb = icmp ult i32 %tb, %seq_len
  br i1 %ctb, label %kv_ld, label %finish

kv_ld:
  %t_ld  = add i32 %tb, %wave
  %ld_ok = icmp ult i32 %t_ld, %seq_len
  br i1 %ld_ok, label %do_kv_ld, label %kv_sync

do_kv_ld:
  %pg_l  = lshr i32 %t_ld, 4
  %pg64  = zext i32 %pg_l to i64
  %ppg   = getelementptr inbounds i32, ptr addrspace(1) %page_table, i64 %pg64
  %phys  = load i32, ptr addrspace(1) %ppg, align 4
  %ph16  = shl i32 %phys, 4
  %tinp  = and i32 %t_ld, 15
  %pslot = or i32 %ph16, %tinp
  %t64   = zext i32 %pslot to i64
  %t512  = shl i64 %t64, 9
  %kv_b  = add i64 %t512, %kvh256
  %kv_o  = add i64 %kv_b, %l8_64
  %sc_i0 = shl i64 %t64, 1
  %sc_id = or i64 %sc_i0, %kvh64
  %kp_r  = call { <4 x float>, <4 x float> } @kv_load8_f32(ptr addrspace(1) %k_cache, ptr addrspace(1) %k_sc, i64 %kv_o, i64 %sc_id)
  %vp_r  = call { <4 x float>, <4 x float> } @kv_load8_f32(ptr addrspace(1) %v_cache, ptr addrspace(1) %v_sc, i64 %kv_o, i64 %sc_id)
  %k0_l  = extractvalue { <4 x float>, <4 x float> } %kp_r, 0
  %k1_l  = extractvalue { <4 x float>, <4 x float> } %kp_r, 1
  %v0_l  = extractvalue { <4 x float>, <4 x float> } %vp_r, 0
  %v1_l  = extractvalue { <4 x float>, <4 x float> } %vp_r, 1
  %k0_h  = fptrunc <4 x float> %k0_l to <4 x half>
  %k1_h  = fptrunc <4 x float> %k1_l to <4 x half>
  %v0_h  = fptrunc <4 x float> %v0_l to <4 x half>
  %v1_h  = fptrunc <4 x float> %v1_l to <4 x half>
  %kh_w  = shufflevector <4 x half> %k0_h, <4 x half> %k1_h, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %vh_w  = shufflevector <4 x half> %v0_h, <4 x half> %v1_h, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  store <8 x half> %kh_w, ptr addrspace(3) %lk_w, align 16
  store <8 x half> %vh_w, ptr addrspace(3) %lv_w, align 16
  br label %kv_sync

kv_sync:
  call void @wg_barrier()
  %rem_k  = sub i32 %seq_len, %tb
  %r_lt8  = icmp ult i32 %rem_k, 8
  %n_j    = select i1 %r_lt8, i32 %rem_k, i32 8
  %r_ge8  = xor i1 %r_lt8, true
  %all_ok = and i1 %r_ge8, %no_bs
  %u      = call { <4 x float>, <4 x float>, float, float } @gqa8_tile8_upd(<4 x float> %o0, <4 x float> %o1, float %m, float %l, <4 x float> %qv0, <4 x float> %qv1, i32 %tb, i32 %n_j, i32 %b_eff, i32 %bsl_eff, i32 %bs_eff, i1 %all_ok, i32 %l8)
  %n0     = extractvalue { <4 x float>, <4 x float>, float, float } %u, 0
  %n1     = extractvalue { <4 x float>, <4 x float>, float, float } %u, 1
  %nm     = extractvalue { <4 x float>, <4 x float>, float, float } %u, 2
  %nl     = extractvalue { <4 x float>, <4 x float>, float, float } %u, 3
  br label %tb_next

tb_next:
  call void @wg_barrier()
  %tb_n   = add i32 %tb, 8
  br label %tb_loop

finish:
  %invl = call float @llvm.amdgcn.rcp.f32(float %l)
  %il0  = insertelement <4 x float> undef, float %invl, i32 0
  %ilv  = shufflevector <4 x float> %il0, <4 x float> undef, <4 x i32> zeroinitializer
  %fo0  = fmul <4 x float> %o0, %ilv
  %fo1  = fmul <4 x float> %o1, %ilv

  %pg0  = getelementptr inbounds float, ptr addrspace(1) %gate_in, i64 %q_off
  %pg1  = getelementptr inbounds float, ptr addrspace(1) %pg0, i64 4
  %gv0  = load <4 x float>, ptr addrspace(1) %pg0, align 16
  %gv1  = load <4 x float>, ptr addrspace(1) %pg1, align 16

  %ge00 = extractelement <4 x float> %gv0, i32 0
  %sg00 = call float @sigmoid_f32(float %ge00)
  %ge01 = extractelement <4 x float> %gv0, i32 1
  %sg01 = call float @sigmoid_f32(float %ge01)
  %ge02 = extractelement <4 x float> %gv0, i32 2
  %sg02 = call float @sigmoid_f32(float %ge02)
  %ge03 = extractelement <4 x float> %gv0, i32 3
  %sg03 = call float @sigmoid_f32(float %ge03)
  %sgv0_0 = insertelement <4 x float> undef,   float %sg00, i32 0
  %sgv0_1 = insertelement <4 x float> %sgv0_0, float %sg01, i32 1
  %sgv0_2 = insertelement <4 x float> %sgv0_1, float %sg02, i32 2
  %sgv0   = insertelement <4 x float> %sgv0_2, float %sg03, i32 3

  %ge10 = extractelement <4 x float> %gv1, i32 0
  %sg10 = call float @sigmoid_f32(float %ge10)
  %ge11 = extractelement <4 x float> %gv1, i32 1
  %sg11 = call float @sigmoid_f32(float %ge11)
  %ge12 = extractelement <4 x float> %gv1, i32 2
  %sg12 = call float @sigmoid_f32(float %ge12)
  %ge13 = extractelement <4 x float> %gv1, i32 3
  %sg13 = call float @sigmoid_f32(float %ge13)
  %sgv1_0 = insertelement <4 x float> undef,   float %sg10, i32 0
  %sgv1_1 = insertelement <4 x float> %sgv1_0, float %sg11, i32 1
  %sgv1_2 = insertelement <4 x float> %sgv1_1, float %sg12, i32 2
  %sgv1   = insertelement <4 x float> %sgv1_2, float %sg13, i32 3

  %out0 = fmul <4 x float> %fo0, %sgv0
  %out1 = fmul <4 x float> %fo1, %sgv1
  %po0  = getelementptr inbounds float, ptr addrspace(1) %attn_out, i64 %q_off
  %po1  = getelementptr inbounds float, ptr addrspace(1) %po0, i64 4
  store <4 x float> %out0, ptr addrspace(1) %po0, align 16
  store <4 x float> %out1, ptr addrspace(1) %po1, align 16
  ret void
}

declare i32 @llvm.amdgcn.sudot4(i1, i32, i1, i32, i32, i1) #3
declare <4 x float> @llvm.fma.v4f32(<4 x float>, <4 x float>, <4 x float>) #3
declare <8 x float> @llvm.fma.v8f32(<8 x float>, <8 x float>, <8 x float>) #3
declare float @llvm.fabs.f32(float) #3
declare float @llvm.minnum.f32(float, float) #3
declare float @llvm.rint.f32(float) #3
declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half>, <16 x half>, <8 x float>) #3
declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1, <4 x i32>, i1, <4 x i32>, <8 x i32>, i1) #3
declare i32 @llvm.amdgcn.workitem.id.x() #3
declare i32 @llvm.amdgcn.workgroup.id.x() #3
declare i32 @llvm.amdgcn.ds.swizzle(i32, i32) #3
declare i32 @llvm.amdgcn.permlanex16(i32, i32, i32, i32, i1, i1) #3
declare float @llvm.fma.f32(float, float, float) #3
declare float @llvm.amdgcn.fdot2(<2 x half>, <2 x half>, float, i1) #3
declare float @llvm.maxnum.f32(float, float) #3
declare float @llvm.amdgcn.rcp.f32(float) #3
declare float @llvm.exp2.f32(float) #3
declare float @llvm.log2.f32(float) #3
declare float @llvm.sqrt.f32(float) #3
declare void @llvm.amdgcn.s.barrier() #4
declare i32 @llvm.amdgcn.ballot.i32(i1) #3
declare i32 @llvm.cttz.i32(i32, i1) #3
declare i32 @llvm.ctpop.i32(i32) #3
declare void @llvm.amdgcn.sched.barrier(i32)
declare float @llvm.amdgcn.cos.f32(float) #3
declare float @llvm.amdgcn.sin.f32(float) #3
declare float @llvm.floor.f32(float) #3





; ---------- 65. v2.9.0 Wave Q5: 8-Wave All-GQA-Heads Bc=32 2-Barrier 100%-Overlap Ping-Pong K/V QSA ----------
; 1 WG = 256 threads (8 waves = ALL 8 GQA heads of 1 KV head!), Br=16, Bc=32, 32 KB LDS (2 WGs/WGP).
; Ping-Pong 100% DRAM/WMMA overlap with ONLY 2 barriers/tile and ONLY 16 prefetch VGPRs:
;   During 32 QK WMMAs + Softmax -> prefetch V_cur (16 VGPRs), then store V_cur to @q12_vt -> bar #1!
;   During 32 PV WMMAs (non-overlapping lo/hi sweeps) -> prefetch K_next (16 VGPRs) -> bar #2!
; Grid: n_qt * 2 * 256, WG: 256 (#8). Descending qt-OUTER.
@q12_k  = internal addrspace(3) global [32 x [32 x <8 x half>]] undef, align 16
@q12_vt = internal addrspace(3) global [256 x [4 x <8 x half>]] undef, align 16

%q12_h4_t = type { <8 x half>, <8 x half>, <8 x half>, <8 x half> }

define internal fastcc void @q12_wg_bar() alwaysinline {
  call void @llvm.amdgcn.sched.barrier(i32 0)
  call void asm sideeffect "s_waitcnt lgkmcnt(0)\0As_barrier", "~{memory}"()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  ret void
}

define internal fastcc float @swap16_f32(float %v, i32 %p16_a) alwaysinline {
  %vi = bitcast float %v to i32
  %ri = call i32 @llvm.amdgcn.ds.bpermute(i32 %p16_a, i32 %vi)
  %rf = bitcast i32 %ri to float
  ret float %rf
}

define internal fastcc <16 x half> @pack_p16(<8 x half> %mine, i32 %p16_a, i32 %half) alwaysinline {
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
  %lo  = select i1 %ish, <8 x half> %mine, <8 x half> %oth
  %hi  = select i1 %ish, <8 x half> %oth,  <8 x half> %mine
  %p16 = shufflevector <8 x half> %lo, <8 x half> %hi, <16 x i32> <i32 0,i32 8,i32 1,i32 9,i32 2,i32 10,i32 3,i32 11,i32 4,i32 12,i32 5,i32 13,i32 6,i32 14,i32 7,i32 15>
  ret <16 x half> %p16
}

define internal fastcc <16 x half> @ld_q16_log2e(ptr addrspace(1) %p) alwaysinline {
  %p1 = getelementptr inbounds half, ptr addrspace(1) %p, i64 8
  %h0 = load <8 x half>, ptr addrspace(1) %p,  align 16
  %h1 = load <8 x half>, ptr addrspace(1) %p1, align 16
  %h16 = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %h16
}

define internal fastcc %q12_h4_t @q12_fetch4_pg(
    ptr addrspace(1) %cache, i32 %ph0, i32 %ph1,
    i32 %tb, i32 %lt0, i32 %max_t1, i32 %max_t, i64 %kv_b64) alwaysinline {
  %t0_p  = add nuw i32 %tb, %lt0
  %t1_p  = add nuw i32 %t0_p, 1
  %ok0   = icmp ult i32 %t0_p, %max_t1
  %ok1   = icmp ult i32 %t1_p, %max_t1
  %tc0   = select i1 %ok0, i32 %t0_p, i32 %max_t
  %tc1   = select i1 %ok1, i32 %t1_p, i32 %max_t
  %hi_pg = icmp uge i32 %lt0, 16
  %phys  = select i1 %hi_pg, i32 %ph1, i32 %ph0
  %ph16  = shl nuw i32 %phys, 4
  %in0   = and i32 %tc0, 15
  %in1   = and i32 %tc1, 15
  %s0    = or i32 %ph16, %in0
  %s1    = or i32 %ph16, %in1
  %s0_64 = zext i32 %s0 to i64
  %s1_64 = zext i32 %s1 to i64
  %r0    = shl nuw i64 %s0_64, 9
  %r1    = shl nuw i64 %s1_64, 9
  %o0    = add nuw i64 %r0, %kv_b64
  %o1    = add nuw i64 %r1, %kv_b64
  %g0a   = getelementptr inbounds half, ptr addrspace(1) %cache, i64 %o0
  %g1a   = getelementptr inbounds half, ptr addrspace(1) %cache, i64 %o1
  %g0b   = getelementptr inbounds half, ptr addrspace(1) %g0a, i64 128
  %g1b   = getelementptr inbounds half, ptr addrspace(1) %g1a, i64 128
  %h0a   = load <8 x half>, ptr addrspace(1) %g0a, align 16
  %h1a   = load <8 x half>, ptr addrspace(1) %g1a, align 16
  %h0b   = load <8 x half>, ptr addrspace(1) %g0b, align 16
  %h1b   = load <8 x half>, ptr addrspace(1) %g1b, align 16
  %v0 = insertvalue %q12_h4_t undef, <8 x half> %h0a, 0
  %v1 = insertvalue %q12_h4_t %v0,   <8 x half> %h1a, 1
  %v2 = insertvalue %q12_h4_t %v1,   <8 x half> %h0b, 2
  %v3 = insertvalue %q12_h4_t %v2,   <8 x half> %h1b, 3
  ret %q12_h4_t %v3
}

define internal fastcc void @q12_store_k4(%q12_h4_t %kv, i32 %lt0, i32 %ld8) alwaysinline {
  %k0a   = extractvalue %q12_h4_t %kv, 0
  %k1a   = extractvalue %q12_h4_t %kv, 1
  %k0b   = extractvalue %q12_h4_t %kv, 2
  %k1b   = extractvalue %q12_h4_t %kv, 3
  %lt1   = add nuw i32 %lt0, 1
  %tsw   = lshr i32 %lt0, 1
  %ksw   = and i32 %tsw, 3
  %kca   = xor i32 %ld8, %ksw
  %ld8h  = add nuw i32 %ld8, 16
  %kcb   = xor i32 %ld8h, %ksw
  %pk0a  = getelementptr inbounds [32 x [32 x <8 x half>]], ptr addrspace(3) @q12_k, i32 0, i32 %lt0, i32 %kca
  %pk1a  = getelementptr inbounds [32 x [32 x <8 x half>]], ptr addrspace(3) @q12_k, i32 0, i32 %lt1, i32 %kca
  %pk0b  = getelementptr inbounds [32 x [32 x <8 x half>]], ptr addrspace(3) @q12_k, i32 0, i32 %lt0, i32 %kcb
  %pk1b  = getelementptr inbounds [32 x [32 x <8 x half>]], ptr addrspace(3) @q12_k, i32 0, i32 %lt1, i32 %kcb
  store <8 x half> %k0a, ptr addrspace(3) %pk0a, align 16
  store <8 x half> %k1a, ptr addrspace(3) %pk1a, align 16
  store <8 x half> %k0b, ptr addrspace(3) %pk0b, align 16
  store <8 x half> %k1b, ptr addrspace(3) %pk1b, align 16
  ret void
}

define internal fastcc void @st_vt_pair8(<8 x half> %v0, <8 x half> %v1, i32 %d_base, i32 %d_hi, i32 %tc, i32 %ti) alwaysinline {
  %e0_0 = extractelement <8 x half> %v0, i32 0
  %e1_0 = extractelement <8 x half> %v1, i32 0
  %p0_0 = insertelement <2 x half> undef, half %e0_0, i32 0
  %p1_0 = insertelement <2 x half> %p0_0, half %e1_0, i32 1
  %vd_0 = add nuw i32 %d_base, 0
  %vsw_0 = xor i32 %d_hi, 0
  %vch_0 = xor i32 %tc, %vsw_0
  %lp_0  = getelementptr inbounds [256 x [4 x <8 x half>]], ptr addrspace(3) @q12_vt, i32 0, i32 %vd_0, i32 %vch_0
  %lph_0 = getelementptr inbounds half, ptr addrspace(3) %lp_0, i32 %ti
  store <2 x half> %p1_0, ptr addrspace(3) %lph_0, align 4
  %e0_1 = extractelement <8 x half> %v0, i32 1
  %e1_1 = extractelement <8 x half> %v1, i32 1
  %p0_1 = insertelement <2 x half> undef, half %e0_1, i32 0
  %p1_1 = insertelement <2 x half> %p0_1, half %e1_1, i32 1
  %vd_1 = add nuw i32 %d_base, 1
  %vsw_1 = xor i32 %d_hi, 0
  %vch_1 = xor i32 %tc, %vsw_1
  %lp_1  = getelementptr inbounds [256 x [4 x <8 x half>]], ptr addrspace(3) @q12_vt, i32 0, i32 %vd_1, i32 %vch_1
  %lph_1 = getelementptr inbounds half, ptr addrspace(3) %lp_1, i32 %ti
  store <2 x half> %p1_1, ptr addrspace(3) %lph_1, align 4
  %e0_2 = extractelement <8 x half> %v0, i32 2
  %e1_2 = extractelement <8 x half> %v1, i32 2
  %p0_2 = insertelement <2 x half> undef, half %e0_2, i32 0
  %p1_2 = insertelement <2 x half> %p0_2, half %e1_2, i32 1
  %vd_2 = add nuw i32 %d_base, 2
  %vsw_2 = xor i32 %d_hi, 1
  %vch_2 = xor i32 %tc, %vsw_2
  %lp_2  = getelementptr inbounds [256 x [4 x <8 x half>]], ptr addrspace(3) @q12_vt, i32 0, i32 %vd_2, i32 %vch_2
  %lph_2 = getelementptr inbounds half, ptr addrspace(3) %lp_2, i32 %ti
  store <2 x half> %p1_2, ptr addrspace(3) %lph_2, align 4
  %e0_3 = extractelement <8 x half> %v0, i32 3
  %e1_3 = extractelement <8 x half> %v1, i32 3
  %p0_3 = insertelement <2 x half> undef, half %e0_3, i32 0
  %p1_3 = insertelement <2 x half> %p0_3, half %e1_3, i32 1
  %vd_3 = add nuw i32 %d_base, 3
  %vsw_3 = xor i32 %d_hi, 1
  %vch_3 = xor i32 %tc, %vsw_3
  %lp_3  = getelementptr inbounds [256 x [4 x <8 x half>]], ptr addrspace(3) @q12_vt, i32 0, i32 %vd_3, i32 %vch_3
  %lph_3 = getelementptr inbounds half, ptr addrspace(3) %lp_3, i32 %ti
  store <2 x half> %p1_3, ptr addrspace(3) %lph_3, align 4
  %e0_4 = extractelement <8 x half> %v0, i32 4
  %e1_4 = extractelement <8 x half> %v1, i32 4
  %p0_4 = insertelement <2 x half> undef, half %e0_4, i32 0
  %p1_4 = insertelement <2 x half> %p0_4, half %e1_4, i32 1
  %vd_4 = add nuw i32 %d_base, 4
  %vsw_4 = xor i32 %d_hi, 2
  %vch_4 = xor i32 %tc, %vsw_4
  %lp_4  = getelementptr inbounds [256 x [4 x <8 x half>]], ptr addrspace(3) @q12_vt, i32 0, i32 %vd_4, i32 %vch_4
  %lph_4 = getelementptr inbounds half, ptr addrspace(3) %lp_4, i32 %ti
  store <2 x half> %p1_4, ptr addrspace(3) %lph_4, align 4
  %e0_5 = extractelement <8 x half> %v0, i32 5
  %e1_5 = extractelement <8 x half> %v1, i32 5
  %p0_5 = insertelement <2 x half> undef, half %e0_5, i32 0
  %p1_5 = insertelement <2 x half> %p0_5, half %e1_5, i32 1
  %vd_5 = add nuw i32 %d_base, 5
  %vsw_5 = xor i32 %d_hi, 2
  %vch_5 = xor i32 %tc, %vsw_5
  %lp_5  = getelementptr inbounds [256 x [4 x <8 x half>]], ptr addrspace(3) @q12_vt, i32 0, i32 %vd_5, i32 %vch_5
  %lph_5 = getelementptr inbounds half, ptr addrspace(3) %lp_5, i32 %ti
  store <2 x half> %p1_5, ptr addrspace(3) %lph_5, align 4
  %e0_6 = extractelement <8 x half> %v0, i32 6
  %e1_6 = extractelement <8 x half> %v1, i32 6
  %p0_6 = insertelement <2 x half> undef, half %e0_6, i32 0
  %p1_6 = insertelement <2 x half> %p0_6, half %e1_6, i32 1
  %vd_6 = add nuw i32 %d_base, 6
  %vsw_6 = xor i32 %d_hi, 3
  %vch_6 = xor i32 %tc, %vsw_6
  %lp_6  = getelementptr inbounds [256 x [4 x <8 x half>]], ptr addrspace(3) @q12_vt, i32 0, i32 %vd_6, i32 %vch_6
  %lph_6 = getelementptr inbounds half, ptr addrspace(3) %lp_6, i32 %ti
  store <2 x half> %p1_6, ptr addrspace(3) %lph_6, align 4
  %e0_7 = extractelement <8 x half> %v0, i32 7
  %e1_7 = extractelement <8 x half> %v1, i32 7
  %p0_7 = insertelement <2 x half> undef, half %e0_7, i32 0
  %p1_7 = insertelement <2 x half> %p0_7, half %e1_7, i32 1
  %vd_7 = add nuw i32 %d_base, 7
  %vsw_7 = xor i32 %d_hi, 3
  %vch_7 = xor i32 %tc, %vsw_7
  %lp_7  = getelementptr inbounds [256 x [4 x <8 x half>]], ptr addrspace(3) @q12_vt, i32 0, i32 %vd_7, i32 %vch_7
  %lph_7 = getelementptr inbounds half, ptr addrspace(3) %lp_7, i32 %ti
  store <2 x half> %p1_7, ptr addrspace(3) %lph_7, align 4
  ret void
}

define internal fastcc <16 x half> @ld_k32(i32 %r, i32 %c0, i32 %c1) alwaysinline {
  %p0 = getelementptr inbounds [32 x [32 x <8 x half>]], ptr addrspace(3) @q12_k, i32 0, i32 %r, i32 %c0
  %p1 = getelementptr inbounds [32 x [32 x <8 x half>]], ptr addrspace(3) @q12_k, i32 0, i32 %r, i32 %c1
  %h0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %h1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r16 = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r16
}

define internal fastcc <16 x half> @ld_vt32(i32 %d, i32 %c0, i32 %c1) alwaysinline {
  %p0 = getelementptr inbounds [256 x [4 x <8 x half>]], ptr addrspace(3) @q12_vt, i32 0, i32 %d, i32 %c0
  %p1 = getelementptr inbounds [256 x [4 x <8 x half>]], ptr addrspace(3) @q12_vt, i32 0, i32 %d, i32 %c1
  %h0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %h1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r16 = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r16
}

define internal fastcc <8 x float> @mask8(<8 x float> %s, i32 %t0, i32 %qpos) alwaysinline {
  %t_0 = add nuw i32 %t0, 0
  %ok_0 = icmp ule i32 %t_0, %qpos
  %e_0 = extractelement <8 x float> %s, i32 0
  %m_0 = select i1 %ok_0, float %e_0, float -1.0e30
  %v_0 = insertelement <8 x float> %s, float %m_0, i32 0
  %t_1 = add nuw i32 %t0, 2
  %ok_1 = icmp ule i32 %t_1, %qpos
  %e_1 = extractelement <8 x float> %v_0, i32 1
  %m_1 = select i1 %ok_1, float %e_1, float -1.0e30
  %v_1 = insertelement <8 x float> %v_0, float %m_1, i32 1
  %t_2 = add nuw i32 %t0, 4
  %ok_2 = icmp ule i32 %t_2, %qpos
  %e_2 = extractelement <8 x float> %v_1, i32 2
  %m_2 = select i1 %ok_2, float %e_2, float -1.0e30
  %v_2 = insertelement <8 x float> %v_1, float %m_2, i32 2
  %t_3 = add nuw i32 %t0, 6
  %ok_3 = icmp ule i32 %t_3, %qpos
  %e_3 = extractelement <8 x float> %v_2, i32 3
  %m_3 = select i1 %ok_3, float %e_3, float -1.0e30
  %v_3 = insertelement <8 x float> %v_2, float %m_3, i32 3
  %t_4 = add nuw i32 %t0, 8
  %ok_4 = icmp ule i32 %t_4, %qpos
  %e_4 = extractelement <8 x float> %v_3, i32 4
  %m_4 = select i1 %ok_4, float %e_4, float -1.0e30
  %v_4 = insertelement <8 x float> %v_3, float %m_4, i32 4
  %t_5 = add nuw i32 %t0, 10
  %ok_5 = icmp ule i32 %t_5, %qpos
  %e_5 = extractelement <8 x float> %v_4, i32 5
  %m_5 = select i1 %ok_5, float %e_5, float -1.0e30
  %v_5 = insertelement <8 x float> %v_4, float %m_5, i32 5
  %t_6 = add nuw i32 %t0, 12
  %ok_6 = icmp ule i32 %t_6, %qpos
  %e_6 = extractelement <8 x float> %v_5, i32 6
  %m_6 = select i1 %ok_6, float %e_6, float -1.0e30
  %v_6 = insertelement <8 x float> %v_5, float %m_6, i32 6
  %t_7 = add nuw i32 %t0, 14
  %ok_7 = icmp ule i32 %t_7, %qpos
  %e_7 = extractelement <8 x float> %v_6, i32 7
  %m_7 = select i1 %ok_7, float %e_7, float -1.0e30
  %v_7 = insertelement <8 x float> %v_6, float %m_7, i32 7
  ret <8 x float> %v_7
}

define internal fastcc float @max8(<8 x float> %v) alwaysinline {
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

define internal fastcc { <8 x half>, float } @exp8_f16(<8 x float> %v, float %m) alwaysinline {
  %m0 = insertelement <8 x float> undef, float %m, i32 0
  %m8 = shufflevector <8 x float> %m0, <8 x float> undef, <8 x i32> zeroinitializer
  %d  = fsub <8 x float> %v, %m8
  %d_0 = extractelement <8 x float> %d, i32 0
  %e_0 = call float @llvm.exp2.f32(float %d_0)
  %h_0 = fptrunc float %e_0 to half
  %vh_0 = insertelement <8 x half> undef, half %h_0, i32 0
  %s_0 = fadd float 0.0, %e_0
  %d_1 = extractelement <8 x float> %d, i32 1
  %e_1 = call float @llvm.exp2.f32(float %d_1)
  %h_1 = fptrunc float %e_1 to half
  %vh_1 = insertelement <8 x half> %vh_0, half %h_1, i32 1
  %s_1 = fadd float %s_0, %e_1
  %d_2 = extractelement <8 x float> %d, i32 2
  %e_2 = call float @llvm.exp2.f32(float %d_2)
  %h_2 = fptrunc float %e_2 to half
  %vh_2 = insertelement <8 x half> %vh_1, half %h_2, i32 2
  %s_2 = fadd float %s_1, %e_2
  %d_3 = extractelement <8 x float> %d, i32 3
  %e_3 = call float @llvm.exp2.f32(float %d_3)
  %h_3 = fptrunc float %e_3 to half
  %vh_3 = insertelement <8 x half> %vh_2, half %h_3, i32 3
  %s_3 = fadd float %s_2, %e_3
  %d_4 = extractelement <8 x float> %d, i32 4
  %e_4 = call float @llvm.exp2.f32(float %d_4)
  %h_4 = fptrunc float %e_4 to half
  %vh_4 = insertelement <8 x half> %vh_3, half %h_4, i32 4
  %s_4 = fadd float %s_3, %e_4
  %d_5 = extractelement <8 x float> %d, i32 5
  %e_5 = call float @llvm.exp2.f32(float %d_5)
  %h_5 = fptrunc float %e_5 to half
  %vh_5 = insertelement <8 x half> %vh_4, half %h_5, i32 5
  %s_5 = fadd float %s_4, %e_5
  %d_6 = extractelement <8 x float> %d, i32 6
  %e_6 = call float @llvm.exp2.f32(float %d_6)
  %h_6 = fptrunc float %e_6 to half
  %vh_6 = insertelement <8 x half> %vh_5, half %h_6, i32 6
  %s_6 = fadd float %s_5, %e_6
  %d_7 = extractelement <8 x float> %d, i32 7
  %e_7 = call float @llvm.exp2.f32(float %d_7)
  %h_7 = fptrunc float %e_7 to half
  %vh_7 = insertelement <8 x half> %vh_6, half %h_7, i32 7
  %s_7 = fadd float %s_6, %e_7
  %r0 = insertvalue { <8 x half>, float } undef, <8 x half> %vh_7, 0
  %r1 = insertvalue { <8 x half>, float } %r0,   float %s_7, 1
  ret { <8 x half>, float } %r1
}

define amdgpu_kernel void @qsa_flash_wmma_8w_w32(
    ptr addrspace(1) noalias readonly %q_in_all,
    ptr addrspace(1) noalias readonly %gate_in_all,
    ptr addrspace(1) noalias readonly %k_cache,
    ptr addrspace(1) noalias readonly %v_cache,
    ptr addrspace(1) noalias readonly %k_sc,
    ptr addrspace(1) noalias readonly %v_sc,
    ptr addrspace(1) noalias readonly %page_table,
    ptr addrspace(1) noalias writeonly %attn_out_all,
    i32 %base_pos, i32 %B) #8 {
entry:
  %tid    = call i32 @llvm.amdgcn.workitem.id.x()
  %gid    = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave   = lshr i32 %tid, 5     ; 0..7 = ALL 8 GQA heads of 1 KV head (ZERO Split-D, 2 barriers/tile, 2x less KV BW!)
  %lane   = and i32 %tid, 31
  %l16    = and i32 %lane, 15
  %half   = lshr i32 %lane, 4
  %p16_l  = xor i32 %lane, 16
  %p16_a  = shl nuw i32 %p16_l, 2

  %out_f16 = icmp slt i32 %B, 0
  %B_m    = and i32 %B, 2147483647
  %Bp15   = add nuw i32 %B_m, 15
  %n_qt   = lshr i32 %Bp15, 4
  %n_qt1  = sub nuw i32 %n_qt, 1
  ; kvh-OUTER, ALL 8 GQA heads per WG (1 wave/head, full D=256 in 128 VGPR O + L1D-hot Q, 0 S-reduce!)
  %kvh    = udiv i32 %gid, %n_qt
  %qt_r   = urem i32 %gid, %n_qt
  %qt     = sub nuw i32 %n_qt1, %qt_r
  %kvh8   = shl nuw i32 %kvh, 3
  %h_abs  = or i32 %kvh8, %wave

  %q_b0   = shl nuw i32 %qt, 4
  %Bm1    = sub nuw i32 %B_m, 1
  %q_row  = add nuw i32 %q_b0, %l16
  %q_ok   = icmp ult i32 %q_row, %B_m
  %q_cl   = select i1 %q_ok, i32 %q_row, i32 %Bm1
  %q_pos  = add nuw i32 %base_pos, %q_cl
  %p_w0   = add nuw i32 %base_pos, %q_b0

  %qt_end = add nuw i32 %q_b0, 15
  %qe_ok  = icmp ult i32 %qt_end, %B_m
  %q_max  = select i1 %qe_ok, i32 %qt_end, i32 %Bm1
  %max_t  = add nuw i32 %base_pos, %q_max
  %max_t1 = add nuw i32 %max_t, 1

  %q_cl64 = zext i32 %q_cl to i64
  %ha64   = zext i32 %h_abs to i64
  %h_256  = shl nuw i64 %ha64, 8
  %q_off0 = shl nuw i64 %q_cl64, 12
  %q_off  = add nuw i64 %q_off0, %h_256
  %pq_base = getelementptr inbounds half, ptr addrspace(1) %q_in_all, i64 %q_off

  %kvh64  = zext i32 %kvh to i64
  %kvh256 = shl nuw i64 %kvh64, 8
  %ld_tg  = lshr i32 %tid, 4     ; 0..15 -> ld_t0 = 0,2,...,30
  %ld_t0  = shl nuw i32 %ld_tg, 1
  %ld_d8  = and i32 %tid, 15     ; 0..15 -> d_a = ld_d8*8, d_b = d_a+128
  %ld_da  = shl nuw i32 %ld_d8, 3
  %ld_da64 = zext i32 %ld_da to i64
  %kv_b64 = add nuw i64 %kvh256, %ld_da64

  ; Prologue: scalar page_table load + fetch & store K_0 into @q12_k!
  %pg_max = lshr i32 %max_t, 4
  %ph0_0  = load i32, ptr addrspace(1) %page_table, align 4
  %pg1_0_ok = icmp ugt i32 %pg_max, 0
  %pg1_0  = select i1 %pg1_0_ok, i64 1, i64 0
  %ppg1_0 = getelementptr inbounds i32, ptr addrspace(1) %page_table, i64 %pg1_0
  %ph1_0  = load i32, ptr addrspace(1) %ppg1_0, align 4
  %k_init = call fastcc %q12_h4_t @q12_fetch4_pg(ptr addrspace(1) %k_cache, i32 %ph0_0, i32 %ph1_0, i32 0, i32 %ld_t0, i32 %max_t1, i32 %max_t, i64 %kv_b64)
  call fastcc void @q12_store_k4(%q12_h4_t %k_init, i32 %ld_t0, i32 %ld_d8)
  call fastcc void @q12_wg_bar()
  br label %t_body

t_body:
  %tb  = phi i32 [ 0, %entry ], [ %tb_n, %pv_go ]
  %ph0 = phi i32 [ %ph0_0, %entry ], [ %ph0_n, %pv_go ]
  %ph1 = phi i32 [ %ph1_0, %entry ], [ %ph1_n, %pv_go ]
  %m   = phi float [ -1.0e30, %entry ], [ %m_new, %pv_go ]
  %l   = phi float [ 0.0,     %entry ], [ %l_new, %pv_go ]
  %o0  = phi <8 x float> [ zeroinitializer, %entry ], [ %on0,  %pv_go ]
  %o1  = phi <8 x float> [ zeroinitializer, %entry ], [ %on1,  %pv_go ]
  %o2  = phi <8 x float> [ zeroinitializer, %entry ], [ %on2,  %pv_go ]
  %o3  = phi <8 x float> [ zeroinitializer, %entry ], [ %on3,  %pv_go ]
  %o4  = phi <8 x float> [ zeroinitializer, %entry ], [ %on4,  %pv_go ]
  %o5  = phi <8 x float> [ zeroinitializer, %entry ], [ %on5,  %pv_go ]
  %o6  = phi <8 x float> [ zeroinitializer, %entry ], [ %on6,  %pv_go ]
  %o7  = phi <8 x float> [ zeroinitializer, %entry ], [ %on7,  %pv_go ]
  %o8  = phi <8 x float> [ zeroinitializer, %entry ], [ %on8,  %pv_go ]
  %o9  = phi <8 x float> [ zeroinitializer, %entry ], [ %on9,  %pv_go ]
  %o10 = phi <8 x float> [ zeroinitializer, %entry ], [ %on10, %pv_go ]
  %o11 = phi <8 x float> [ zeroinitializer, %entry ], [ %on11, %pv_go ]
  %o12 = phi <8 x float> [ zeroinitializer, %entry ], [ %on12, %pv_go ]
  %o13 = phi <8 x float> [ zeroinitializer, %entry ], [ %on13, %pv_go ]
  %o14 = phi <8 x float> [ zeroinitializer, %entry ], [ %on14, %pv_go ]
  %o15 = phi <8 x float> [ zeroinitializer, %entry ], [ %on15, %pv_go ]

  %z0     = and i32 %tb, 1
  %lt0_b  = or i32 %ld_t0, %z0
  %ld8_b  = or i32 %ld_d8, %z0
  %lda_b  = or i32 %ld_da, %z0
  %l16_b  = or i32 %l16, %z0
  %rhi_b  = or i32 %l16_b, 16
  %l16_s  = lshr i32 %l16_b, 1
  %k_rsw  = and i32 %l16_s, 3

  ; 1. PREFETCH V_cur BEFORE 32 QK WMMAs (100% V_cur DRAM/MALL overlap!)
  %v_cur  = call fastcc %q12_h4_t @q12_fetch4_pg(ptr addrspace(1) %v_cache, i32 %ph0, i32 %ph1, i32 %tb, i32 %lt0_b, i32 %max_t1, i32 %max_t, i64 %kv_b64)
  call void @llvm.amdgcn.sched.barrier(i32 0)

  ; 2. 32 QK WMMAs across FULL D=256 (Q[16,256] is 100% L1D-hot: 32 KB/CU, 2x-unrolled pipelined loop -> 0 spills!)
  br label %qk_loop
qk_loop:
  %qk   = phi i32 [ 0, %t_body ], [ %qk_n, %qk_loop ]
  %slo_p = phi <8 x float> [ zeroinitializer, %t_body ], [ %slo_b, %qk_loop ]
  %shi_p = phi <8 x float> [ zeroinitializer, %t_body ], [ %shi_b, %qk_loop ]
  %qd0  = shl nuw i32 %qk, 4
  %qd0_64 = zext i32 %qd0 to i64
  %pq_a = getelementptr inbounds half, ptr addrspace(1) %pq_base, i64 %qd0_64
  %pq_b = getelementptr inbounds half, ptr addrspace(1) %pq_a, i64 16
  %qa   = call fastcc <16 x half> @ld_q16_log2e(ptr addrspace(1) %pq_a)
  %qb   = call fastcc <16 x half> @ld_q16_log2e(ptr addrspace(1) %pq_b)
  %kc0  = shl nuw i32 %qk, 1
  %kc1  = or i32 %kc0, 1
  %kc2  = or i32 %kc0, 2
  %kc3  = or i32 %kc0, 3
  %ks0  = xor i32 %kc0, %k_rsw
  %ks1  = xor i32 %kc1, %k_rsw
  %ks2  = xor i32 %kc2, %k_rsw
  %ks3  = xor i32 %kc3, %k_rsw
  %klo_a = call fastcc <16 x half> @ld_k32(i32 %l16_b, i32 %ks0, i32 %ks1)
  %khi_a = call fastcc <16 x half> @ld_k32(i32 %rhi_b, i32 %ks0, i32 %ks1)
  %slo_a = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %klo_a, <16 x half> %qa, <8 x float> %slo_p)
  %shi_a = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %khi_a, <16 x half> %qa, <8 x float> %shi_p)
  %klo_b = call fastcc <16 x half> @ld_k32(i32 %l16_b, i32 %ks2, i32 %ks3)
  %khi_b = call fastcc <16 x half> @ld_k32(i32 %rhi_b, i32 %ks2, i32 %ks3)
  %slo_b = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %klo_b, <16 x half> %qb, <8 x float> %slo_a)
  %shi_b = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %khi_b, <16 x half> %qb, <8 x float> %shi_a)
  %qk_n = add nuw i32 %qk, 2
  %qkc  = icmp ult i32 %qk_n, 16
  br i1 %qkc, label %qk_loop, label %qk_done, !llvm.loop !0

qk_done:
  ; 3. Store ALREADY-ARRIVED V_cur into @q12_vt (@q12_vt dead since BAR #2!) + early K_next prefetch + BAR #1 (ONLY 2 BARRIERS TOTAL!)
  %v0a    = extractvalue %q12_h4_t %v_cur, 0
  %v1a    = extractvalue %q12_h4_t %v_cur, 1
  %v0b    = extractvalue %q12_h4_t %v_cur, 2
  %v1b    = extractvalue %q12_h4_t %v_cur, 3
  %v_tc   = lshr i32 %lt0_b, 3
  %v_ti   = and i32 %lt0_b, 7
  %d_hi_a = and i32 %ld8_b, 3
  %ldb_b  = add nuw i32 %lda_b, 128
  call fastcc void @st_vt_pair8(<8 x half> %v0a, <8 x half> %v1a, i32 %lda_b, i32 %d_hi_a, i32 %v_tc, i32 %v_ti)
  call fastcc void @st_vt_pair8(<8 x half> %v0b, <8 x half> %v1b, i32 %ldb_b, i32 %d_hi_a, i32 %v_tc, i32 %v_ti)
  %tb_n   = add nuw i32 %tb, 32
  %more   = icmp ult i32 %tb_n, %max_t1
  %tb_pf  = select i1 %more, i32 %tb_n, i32 %tb
  %pg0_n  = lshr i32 %tb_pf, 4
  %pg1_n0 = add nuw i32 %pg0_n, 1
  %pg1_ok = icmp ule i32 %pg1_n0, %pg_max
  %pg1_n  = select i1 %pg1_ok, i32 %pg1_n0, i32 %pg_max
  %pg0_64 = zext i32 %pg0_n to i64
  %pg1_64 = zext i32 %pg1_n to i64
  %ppg0_n = getelementptr inbounds i32, ptr addrspace(1) %page_table, i64 %pg0_64
  %ppg1_n = getelementptr inbounds i32, ptr addrspace(1) %page_table, i64 %pg1_64
  %ph0_n  = load i32, ptr addrspace(1) %ppg0_n, align 4
  %ph1_n  = load i32, ptr addrspace(1) %ppg1_n, align 4
  %k_nx   = call fastcc %q12_h4_t @q12_fetch4_pg(ptr addrspace(1) %k_cache, i32 %ph0_n, i32 %ph1_n, i32 %tb_pf, i32 %lt0_b, i32 %max_t1, i32 %max_t, i64 %kv_b64)
  call fastcc void @q12_wg_bar()

  ; 4. Unmasked Fast / Boundary-Masked Online Softmax + pack_p16 (ZERO Split-D S-reduction! K_next in flight!)
  %tb31  = add nuw i32 %tb, 31
  %unmsk = icmp ule i32 %tb31, %p_w0
  br i1 %unmsk, label %sm_go, label %sm_msk
sm_msk:
  %t0_lo = add nuw i32 %tb, %half
  %t0_hi = add nuw i32 %t0_lo, 16
  %sm_lo = call fastcc <8 x float> @mask8(<8 x float> %slo_b, i32 %t0_lo, i32 %q_pos)
  %sm_hi = call fastcc <8 x float> @mask8(<8 x float> %shi_b, i32 %t0_hi, i32 %q_pos)
  br label %sm_go
sm_go:
  %s_lo  = phi <8 x float> [ %slo_b, %qk_done ], [ %sm_lo, %sm_msk ]
  %s_hi  = phi <8 x float> [ %shi_b, %qk_done ], [ %sm_hi, %sm_msk ]
  %mlo   = call fastcc float @max8(<8 x float> %s_lo)
  %mhi   = call fastcc float @max8(<8 x float> %s_hi)
  %m_m   = call float @llvm.maxnum.f32(float %mlo, float %mhi)
  %m_o   = call fastcc float @swap16_f32(float %m_m, i32 %p16_a)
  %m_b   = call float @llvm.maxnum.f32(float %m_m, float %m_o)
  %m_new = call float @llvm.maxnum.f32(float %m, float %m_b)
  %dm    = fsub float %m, %m_new
  %alpha = call float @llvm.exp2.f32(float %dm)
  %ep_lo = call fastcc { <8 x half>, float } @exp8_f16(<8 x float> %s_lo, float %m_new)
  %ph_lo = extractvalue { <8 x half>, float } %ep_lo, 0
  %sl_0  = extractvalue { <8 x half>, float } %ep_lo, 1
  %ep_hi = call fastcc { <8 x half>, float } @exp8_f16(<8 x float> %s_hi, float %m_new)
  %ph_hi = extractvalue { <8 x half>, float } %ep_hi, 0
  %sl_1  = extractvalue { <8 x half>, float } %ep_hi, 1
  %s_m   = fadd float %sl_0, %sl_1
  %s_o   = call fastcc float @swap16_f32(float %s_m, i32 %p16_a)
  %s_b   = fadd float %s_m, %s_o
  %l_new = call float @llvm.fma.f32(float %l, float %alpha, float %s_b)
  %p16_lo = call fastcc <16 x half> @pack_p16(<8 x half> %ph_lo, i32 %p16_a, i32 %half)
  %p16_hi = call fastcc <16 x half> @pack_p16(<8 x half> %ph_hi, i32 %p16_a, i32 %half)
  call void @llvm.amdgcn.sched.barrier(i32 0)

  ; 5. 32 PV WMMAs across FULL D=256 in 2 non-overlapping 16-WMMA sweeps (0 RAW hazards!)
  %need_sc = fcmp one float %m_new, %m
  br i1 %need_sc, label %pv_sc, label %pv_go
pv_sc:
  %a0    = insertelement <8 x float> undef, float %alpha, i32 0
  %a8    = shufflevector <8 x float> %a0, <8 x float> undef, <8 x i32> zeroinitializer
  %sc_0  = fmul <8 x float> %o0,  %a8
  %sc_1  = fmul <8 x float> %o1,  %a8
  %sc_2  = fmul <8 x float> %o2,  %a8
  %sc_3  = fmul <8 x float> %o3,  %a8
  %sc_4  = fmul <8 x float> %o4,  %a8
  %sc_5  = fmul <8 x float> %o5,  %a8
  %sc_6  = fmul <8 x float> %o6,  %a8
  %sc_7  = fmul <8 x float> %o7,  %a8
  %sc_8  = fmul <8 x float> %o8,  %a8
  %sc_9  = fmul <8 x float> %o9,  %a8
  %sc_10 = fmul <8 x float> %o10, %a8
  %sc_11 = fmul <8 x float> %o11, %a8
  %sc_12 = fmul <8 x float> %o12, %a8
  %sc_13 = fmul <8 x float> %o13, %a8
  %sc_14 = fmul <8 x float> %o14, %a8
  %sc_15 = fmul <8 x float> %o15, %a8
  br label %pv_go
pv_go:
  %os_0  = phi <8 x float> [ %o0,  %sm_go ], [ %sc_0,  %pv_sc ]
  %os_1  = phi <8 x float> [ %o1,  %sm_go ], [ %sc_1,  %pv_sc ]
  %os_2  = phi <8 x float> [ %o2,  %sm_go ], [ %sc_2,  %pv_sc ]
  %os_3  = phi <8 x float> [ %o3,  %sm_go ], [ %sc_3,  %pv_sc ]
  %os_4  = phi <8 x float> [ %o4,  %sm_go ], [ %sc_4,  %pv_sc ]
  %os_5  = phi <8 x float> [ %o5,  %sm_go ], [ %sc_5,  %pv_sc ]
  %os_6  = phi <8 x float> [ %o6,  %sm_go ], [ %sc_6,  %pv_sc ]
  %os_7  = phi <8 x float> [ %o7,  %sm_go ], [ %sc_7,  %pv_sc ]
  %os_8  = phi <8 x float> [ %o8,  %sm_go ], [ %sc_8,  %pv_sc ]
  %os_9  = phi <8 x float> [ %o9,  %sm_go ], [ %sc_9,  %pv_sc ]
  %os_10 = phi <8 x float> [ %o10, %sm_go ], [ %sc_10, %pv_sc ]
  %os_11 = phi <8 x float> [ %o11, %sm_go ], [ %sc_11, %pv_sc ]
  %os_12 = phi <8 x float> [ %o12, %sm_go ], [ %sc_12, %pv_sc ]
  %os_13 = phi <8 x float> [ %o13, %sm_go ], [ %sc_13, %pv_sc ]
  %os_14 = phi <8 x float> [ %o14, %sm_go ], [ %sc_14, %pv_sc ]
  %os_15 = phi <8 x float> [ %o15, %sm_go ], [ %sc_15, %pv_sc ]
  %vsh_e = lshr i32 %l16_b, 3
  %vhm_e = and i32 %vsh_e, 3
  %vsw_e = xor i32 %vhm_e, %k_rsw
  %vc_0  = xor i32 0, %vsw_e
  %vc_1  = xor i32 1, %vsw_e
  %vc_2  = xor i32 2, %vsw_e
  %vc_3  = xor i32 3, %vsw_e

  %vd_0  = add nuw i32 %l16_b, 0
  %vd_1  = add nuw i32 %l16_b, 16
  %vd_2  = add nuw i32 %l16_b, 32
  %vd_3  = add nuw i32 %l16_b, 48
  %vd_4  = add nuw i32 %l16_b, 64
  %vd_5  = add nuw i32 %l16_b, 80
  %vd_6  = add nuw i32 %l16_b, 96
  %vd_7  = add nuw i32 %l16_b, 112
  %vd_8  = add nuw i32 %l16_b, 128
  %vd_9  = add nuw i32 %l16_b, 144
  %vd_10 = add nuw i32 %l16_b, 160
  %vd_11 = add nuw i32 %l16_b, 176
  %vd_12 = add nuw i32 %l16_b, 192
  %vd_13 = add nuw i32 %l16_b, 208
  %vd_14 = add nuw i32 %l16_b, 224
  %vd_15 = add nuw i32 %l16_b, 240
  %vlo_0  = call fastcc <16 x half> @ld_vt32(i32 %vd_0,  i32 %vc_0, i32 %vc_1)
  %om_0   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vlo_0,  <16 x half> %p16_lo, <8 x float> %os_0)
  %vlo_1  = call fastcc <16 x half> @ld_vt32(i32 %vd_1,  i32 %vc_2, i32 %vc_3)
  %om_1   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vlo_1,  <16 x half> %p16_lo, <8 x float> %os_1)
  %vlo_2  = call fastcc <16 x half> @ld_vt32(i32 %vd_2,  i32 %vc_0, i32 %vc_1)
  %om_2   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vlo_2,  <16 x half> %p16_lo, <8 x float> %os_2)
  %vlo_3  = call fastcc <16 x half> @ld_vt32(i32 %vd_3,  i32 %vc_2, i32 %vc_3)
  %om_3   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vlo_3,  <16 x half> %p16_lo, <8 x float> %os_3)
  %vlo_4  = call fastcc <16 x half> @ld_vt32(i32 %vd_4,  i32 %vc_0, i32 %vc_1)
  %om_4   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vlo_4,  <16 x half> %p16_lo, <8 x float> %os_4)
  %vlo_5  = call fastcc <16 x half> @ld_vt32(i32 %vd_5,  i32 %vc_2, i32 %vc_3)
  %om_5   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vlo_5,  <16 x half> %p16_lo, <8 x float> %os_5)
  %vlo_6  = call fastcc <16 x half> @ld_vt32(i32 %vd_6,  i32 %vc_0, i32 %vc_1)
  %om_6   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vlo_6,  <16 x half> %p16_lo, <8 x float> %os_6)
  %vlo_7  = call fastcc <16 x half> @ld_vt32(i32 %vd_7,  i32 %vc_2, i32 %vc_3)
  %om_7   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vlo_7,  <16 x half> %p16_lo, <8 x float> %os_7)
  %vlo_8  = call fastcc <16 x half> @ld_vt32(i32 %vd_8,  i32 %vc_0, i32 %vc_1)
  %om_8   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vlo_8,  <16 x half> %p16_lo, <8 x float> %os_8)
  %vlo_9  = call fastcc <16 x half> @ld_vt32(i32 %vd_9,  i32 %vc_2, i32 %vc_3)
  %om_9   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vlo_9,  <16 x half> %p16_lo, <8 x float> %os_9)
  %vlo_10 = call fastcc <16 x half> @ld_vt32(i32 %vd_10, i32 %vc_0, i32 %vc_1)
  %om_10  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vlo_10, <16 x half> %p16_lo, <8 x float> %os_10)
  %vlo_11 = call fastcc <16 x half> @ld_vt32(i32 %vd_11, i32 %vc_2, i32 %vc_3)
  %om_11  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vlo_11, <16 x half> %p16_lo, <8 x float> %os_11)
  %vlo_12 = call fastcc <16 x half> @ld_vt32(i32 %vd_12, i32 %vc_0, i32 %vc_1)
  %om_12  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vlo_12, <16 x half> %p16_lo, <8 x float> %os_12)
  %vlo_13 = call fastcc <16 x half> @ld_vt32(i32 %vd_13, i32 %vc_2, i32 %vc_3)
  %om_13  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vlo_13, <16 x half> %p16_lo, <8 x float> %os_13)
  %vlo_14 = call fastcc <16 x half> @ld_vt32(i32 %vd_14, i32 %vc_0, i32 %vc_1)
  %om_14  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vlo_14, <16 x half> %p16_lo, <8 x float> %os_14)
  %vlo_15 = call fastcc <16 x half> @ld_vt32(i32 %vd_15, i32 %vc_2, i32 %vc_3)
  %om_15  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vlo_15, <16 x half> %p16_lo, <8 x float> %os_15)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %vhi_0  = call fastcc <16 x half> @ld_vt32(i32 %vd_0,  i32 %vc_2, i32 %vc_3)
  %on0    = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vhi_0,  <16 x half> %p16_hi, <8 x float> %om_0)
  %vhi_1  = call fastcc <16 x half> @ld_vt32(i32 %vd_1,  i32 %vc_0, i32 %vc_1)
  %on1    = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vhi_1,  <16 x half> %p16_hi, <8 x float> %om_1)
  %vhi_2  = call fastcc <16 x half> @ld_vt32(i32 %vd_2,  i32 %vc_2, i32 %vc_3)
  %on2    = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vhi_2,  <16 x half> %p16_hi, <8 x float> %om_2)
  %vhi_3  = call fastcc <16 x half> @ld_vt32(i32 %vd_3,  i32 %vc_0, i32 %vc_1)
  %on3    = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vhi_3,  <16 x half> %p16_hi, <8 x float> %om_3)
  %vhi_4  = call fastcc <16 x half> @ld_vt32(i32 %vd_4,  i32 %vc_2, i32 %vc_3)
  %on4    = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vhi_4,  <16 x half> %p16_hi, <8 x float> %om_4)
  %vhi_5  = call fastcc <16 x half> @ld_vt32(i32 %vd_5,  i32 %vc_0, i32 %vc_1)
  %on5    = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vhi_5,  <16 x half> %p16_hi, <8 x float> %om_5)
  %vhi_6  = call fastcc <16 x half> @ld_vt32(i32 %vd_6,  i32 %vc_2, i32 %vc_3)
  %on6    = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vhi_6,  <16 x half> %p16_hi, <8 x float> %om_6)
  %vhi_7  = call fastcc <16 x half> @ld_vt32(i32 %vd_7,  i32 %vc_0, i32 %vc_1)
  %on7    = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vhi_7,  <16 x half> %p16_hi, <8 x float> %om_7)
  %vhi_8  = call fastcc <16 x half> @ld_vt32(i32 %vd_8,  i32 %vc_2, i32 %vc_3)
  %on8    = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vhi_8,  <16 x half> %p16_hi, <8 x float> %om_8)
  %vhi_9  = call fastcc <16 x half> @ld_vt32(i32 %vd_9,  i32 %vc_0, i32 %vc_1)
  %on9    = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vhi_9,  <16 x half> %p16_hi, <8 x float> %om_9)
  %vhi_10 = call fastcc <16 x half> @ld_vt32(i32 %vd_10, i32 %vc_2, i32 %vc_3)
  %on10   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vhi_10, <16 x half> %p16_hi, <8 x float> %om_10)
  %vhi_11 = call fastcc <16 x half> @ld_vt32(i32 %vd_11, i32 %vc_0, i32 %vc_1)
  %on11   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vhi_11, <16 x half> %p16_hi, <8 x float> %om_11)
  %vhi_12 = call fastcc <16 x half> @ld_vt32(i32 %vd_12, i32 %vc_2, i32 %vc_3)
  %on12   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vhi_12, <16 x half> %p16_hi, <8 x float> %om_12)
  %vhi_13 = call fastcc <16 x half> @ld_vt32(i32 %vd_13, i32 %vc_0, i32 %vc_1)
  %on13   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vhi_13, <16 x half> %p16_hi, <8 x float> %om_13)
  %vhi_14 = call fastcc <16 x half> @ld_vt32(i32 %vd_14, i32 %vc_2, i32 %vc_3)
  %on14   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vhi_14, <16 x half> %p16_hi, <8 x float> %om_14)
  %vhi_15 = call fastcc <16 x half> @ld_vt32(i32 %vd_15, i32 %vc_0, i32 %vc_1)
  %on15   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %vhi_15, <16 x half> %p16_hi, <8 x float> %om_15)
  call void @llvm.amdgcn.sched.barrier(i32 0)

  ; 6. Store ALREADY-ARRIVED K_next into dead @q12_k (dead since BAR #1 -> 0 pre-barrier!) + BAR #2!
  call fastcc void @q12_store_k4(%q12_h4_t %k_nx, i32 %lt0_b, i32 %ld8_b)
  call fastcc void @q12_wg_bar()
  br i1 %more, label %t_body, label %epilogue

epilogue:
  br i1 %q_ok, label %do_st, label %done
do_st:
  %inv_l = call float @llvm.amdgcn.rcp.f32(float %l_new)
  %i0    = insertelement <8 x float> undef, float %inv_l, i32 0
  %i8    = shufflevector <8 x float> %i0, <8 x float> undef, <8 x i32> zeroinitializer
  %p_lds = getelementptr inbounds [256 x <8 x float>], ptr addrspace(3) @q12_k, i32 0, i32 %tid
  %t8    = shl nuw i32 %tid, 3
  br label %ep_d
ep_d:
  %d   = phi i32 [ 0, %do_st ], [ %d_n, %ep_dn ]
  %c1  = icmp eq i32 %d, 1
  %v1  = select i1 %c1, <8 x float> %on1,  <8 x float> %on0
  %c2  = icmp eq i32 %d, 2
  %v2  = select i1 %c2, <8 x float> %on2,  <8 x float> %v1
  %c3  = icmp eq i32 %d, 3
  %v3  = select i1 %c3, <8 x float> %on3,  <8 x float> %v2
  %c4  = icmp eq i32 %d, 4
  %v4  = select i1 %c4, <8 x float> %on4,  <8 x float> %v3
  %c5  = icmp eq i32 %d, 5
  %v5  = select i1 %c5, <8 x float> %on5,  <8 x float> %v4
  %c6  = icmp eq i32 %d, 6
  %v6  = select i1 %c6, <8 x float> %on6,  <8 x float> %v5
  %c7  = icmp eq i32 %d, 7
  %v7  = select i1 %c7, <8 x float> %on7,  <8 x float> %v6
  %c8  = icmp eq i32 %d, 8
  %v8  = select i1 %c8, <8 x float> %on8,  <8 x float> %v7
  %c9  = icmp eq i32 %d, 9
  %v9  = select i1 %c9, <8 x float> %on9,  <8 x float> %v8
  %c10 = icmp eq i32 %d, 10
  %v10 = select i1 %c10, <8 x float> %on10, <8 x float> %v9
  %c11 = icmp eq i32 %d, 11
  %v11 = select i1 %c11, <8 x float> %on11, <8 x float> %v10
  %c12 = icmp eq i32 %d, 12
  %v12 = select i1 %c12, <8 x float> %on12, <8 x float> %v11
  %c13 = icmp eq i32 %d, 13
  %v13 = select i1 %c13, <8 x float> %on13, <8 x float> %v12
  %c14 = icmp eq i32 %d, 14
  %v14 = select i1 %c14, <8 x float> %on14, <8 x float> %v13
  %c15 = icmp eq i32 %d, 15
  %ov8 = select i1 %c15, <8 x float> %on15, <8 x float> %v14
  %fo  = fmul <8 x float> %ov8, %i8
  store <8 x float> %fo, ptr addrspace(3) %p_lds, align 32
  %db  = shl nuw i32 %d, 4
  %d0  = add nuw i32 %db, %half
  br label %ep_i
ep_i:
  %ei   = phi i32 [ 0, %ep_d ], [ %ei_n, %ep_in ]
  %li   = add nuw i32 %t8, %ei
  %pe   = getelementptr inbounds [2048 x float], ptr addrspace(3) @q12_k, i32 0, i32 %li
  %ov   = load float, ptr addrspace(3) %pe, align 4
  %i2   = shl nuw i32 %ei, 1
  %di   = add nuw i32 %d0, %i2
  %d64  = zext i32 %di to i64
  %off  = add nuw i64 %q_off, %d64
  %pg   = getelementptr inbounds float, ptr addrspace(1) %gate_in_all, i64 %off
  %gv   = load float, ptr addrspace(1) %pg, align 4
  %ng   = fmul float %gv, 0xBFF7154760000000
  %eg   = call float @llvm.exp2.f32(float %ng)
  %dg   = fadd float %eg, 1.0
  %sg   = call float @llvm.amdgcn.rcp.f32(float %dg)
  %res  = fmul float %ov, %sg
  br i1 %out_f16, label %sf16, label %sf32
sf16:
  %rh  = fptrunc float %res to half
  %poh = getelementptr inbounds half, ptr addrspace(1) %attn_out_all, i64 %off
  store half %rh, ptr addrspace(1) %poh, align 2
  br label %ep_in
sf32:
  %po  = getelementptr inbounds float, ptr addrspace(1) %attn_out_all, i64 %off
  store float %res, ptr addrspace(1) %po, align 4
  br label %ep_in
ep_in:
  %ei_n = add nuw i32 %ei, 1
  %eic  = icmp ult i32 %ei_n, 8
  br i1 %eic, label %ep_i, label %ep_dn, !llvm.loop !0
ep_dn:
  %d_n = add nuw i32 %d, 1
  %dc  = icmp ult i32 %d_n, 16
  br i1 %dc, label %ep_d, label %done, !llvm.loop !0
done:
  ret void
}


attributes #0 = { "amdgpu-flat-work-group-size"="128,128" "amdgpu-waves-per-eu"="4,16" }
attributes #1 = { "amdgpu-flat-work-group-size"="32,32" "amdgpu-waves-per-eu"="4,16" }
attributes #2 = { "amdgpu-flat-work-group-size"="256,256" "amdgpu-waves-per-eu"="4,16" }
attributes #3 = { nounwind readnone speculatable willreturn }
attributes #4 = { convergent nounwind }
attributes #5 = { "amdgpu-flat-work-group-size"="128,128" "amdgpu-waves-per-eu"="8,16" }
attributes #6 = { "amdgpu-flat-work-group-size"="32,32" "amdgpu-waves-per-eu"="2,16" }
attributes #7 = { "amdgpu-flat-work-group-size"="128,128" "amdgpu-waves-per-eu"="2,16" }
attributes #8 = { "amdgpu-flat-work-group-size"="256,256" "amdgpu-waves-per-eu"="2,16" }
attributes #9 = { "amdgpu-flat-work-group-size"="192,192" "amdgpu-waves-per-eu"="4,16" }
attributes #10 = { "amdgpu-flat-work-group-size"="384,384" }
attributes #11 = { "amdgpu-flat-work-group-size"="64,64" "amdgpu-waves-per-eu"="4,16" }
!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.unroll.disable"}
