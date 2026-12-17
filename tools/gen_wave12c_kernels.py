#!/usr/bin/env python3
"""
Generate Wave 12C v2 zero-spill gfx1151 INT8 WMMA (v_wmma_i32_16x16x16_iu8) prefill kernels
with Q8_256 / Q8_64 block-level integer accumulation (8x fewer scale/bpermute ops & <128 VGPRs!).

Kernels emitted:
  1. ds41_quant_q8_256_w32                    — FP32[B,K] -> x_i8[B,K] + x_sc[K/256,B] + opt x_sum_f16[B,K/32]
  2. ds41_gemm_q5k_wmma32_i8_w32              — Q5_K 64x32 INT8 WMMA + WMMA-FP16 dmin dot (0 bpermute in sb_loop)
  3. ds41_gemm_q5k_grp_wmma32_i8_w32          — Grouped Q5_K (wo_a) 64x32 INT8 WMMA
  4. ds41_moe_gu_swiglu_iq2xxs_wmma32_i8_w32  — Mega-MoE IQ2_XXS GU+SwiGLU (Q8_256 -> Q8_64, 3 KB LDS)
  5. ds41_moe_gu_swiglu_iq2xs_wmma32_i8_w32   — Mega-MoE IQ2_XS  GU+SwiGLU (Q8_256 -> Q8_64, 5 KB LDS)
  6. ds41_moe_dn_scatter_iq2xxs_wmma32_i8_w32 — Mega-MoE IQ2_XXS Down+Scatter (Q8_64 -> FP32, 3 KB LDS)
  7. ds41_moe_dn_scatter_iq2xs_wmma32_i8_w32  — Mega-MoE IQ2_XS  Down+Scatter (Q8_64 -> FP32, 5 KB LDS)
"""

import pathlib

MARKER = "; === WAVE 12C INT8 WMMA PREFILL KERNELS ==="


class IR:
    def __init__(self):
        self.lines = []
        self.n = 0

    def tmp(self, pfx="v"):
        self.n += 1
        return f"%{pfx}{self.n}"

    def raw(self, s):
        self.lines.append(s)

    def op(self, expr, pfx="v"):
        r = self.tmp(pfx)
        self.lines.append(f"  {r} = {expr}")
        return r

    def bperm_f32(self, addr_reg, f32_reg):
        b = self.op(f"bitcast float {f32_reg} to i32")
        p = self.op(f"call i32 @llvm.amdgcn.ds.bpermute(i32 {addr_reg}, i32 {b})")
        return self.op(f"bitcast i32 {p} to float")

    def bperm_i32_to_f32(self, addr_reg, i32_reg):
        p = self.op(f"call i32 @llvm.amdgcn.ds.bpermute(i32 {addr_reg}, i32 {i32_reg})")
        return self.op(f"bitcast i32 {p} to float")

    def text(self):
        return "\n".join(self.lines) + "\n"


def emit_header() -> str:
    return f"""
{MARKER}
declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1, <4 x i32>, i1, <4 x i32>, <8 x i32>, i1) #1
declare i32 @llvm.amdgcn.mul.i24(i32, i32) #1

@w12_gu_iq2_lds    = internal unnamed_addr addrspace(3) global [384 x <2 x i32>] undef, align 16
@w12_gu_iq2xs_lds  = internal unnamed_addr addrspace(3) global [640 x <2 x i32>] undef, align 16
@w12_gu_iq1m_lds   = internal unnamed_addr addrspace(3) global [128 x float] undef, align 16
@w12_dn_iq2_lds    = internal unnamed_addr addrspace(3) global [384 x <2 x i32>] undef, align 16
@w12_dn_iq2xs_lds  = internal unnamed_addr addrspace(3) global [640 x <2 x i32>] undef, align 16

define internal <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %pqs, ptr addrspace(1) %pqh, i32 %qs_sh, i32 %qh_bit) alwaysinline {{
  %qv  = load <4 x i32>, ptr addrspace(1) %pqs, align 4
  %hv  = load <4 x i32>, ptr addrspace(1) %pqh, align 4
  %vs0 = insertelement <4 x i32> poison, i32 %qs_sh, i32 0
  %vqs = shufflevector <4 x i32> %vs0, <4 x i32> poison, <4 x i32> zeroinitializer
  %vb0 = insertelement <4 x i32> poison, i32 %qh_bit, i32 0
  %vqb = shufflevector <4 x i32> %vb0, <4 x i32> poison, <4 x i32> zeroinitializer
  %qs  = lshr <4 x i32> %qv, %vqs
  %ql  = and  <4 x i32> %qs, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %hs  = lshr <4 x i32> %hv, %vqb
  %ha  = and  <4 x i32> %hs, <i32 16843009, i32 16843009, i32 16843009, i32 16843009>
  %hh  = shl  <4 x i32> %ha, <i32 4, i32 4, i32 4, i32 4>
  %wb  = or   <4 x i32> %ql, %hh
  ret <4 x i32> %wb
}}

define internal <2 x i32> @w12_sign_i8_8(<2 x i32> %gr, <2 x i32> %sm) alwaysinline {{
  %x = xor <2 x i32> %gr, %sm
  %a = and <2 x i32> %sm, <i32 16843009, i32 16843009>
  %w = add <2 x i32> %x, %a
  ret <2 x i32> %w
}}

define internal <2 x i32> @w12_iq1m_i8_8(<2 x i32> %gr, i1 %neg) alwaysinline {{
  %s3  = shl <2 x i32> %gr, <i32 3, i32 3>
  %y   = and <2 x i32> %s3, <i32 -117901064, i32 -117901064>
  %wp  = or  <2 x i32> %y, <i32 16843009, i32 16843009>
  %yf  = xor <2 x i32> %y, <i32 -2139062144, i32 -2139062144>
  %ym  = sub <2 x i32> %yf, <i32 16843009, i32 16843009>
  %wn  = xor <2 x i32> %ym, <i32 -2139062144, i32 -2139062144>
  %w   = select i1 %neg, <2 x i32> %wn, <2 x i32> %wp
  ret <2 x i32> %w
}}

define internal float @w12_iq1m_d(i32 %sc_lo, i32 %sc_hi) alwaysinline {{
  %a0 = lshr i32 %sc_lo, 12
  %b0 = and  i32 %a0, 15
  %a1 = lshr i32 %sc_lo, 24
  %b1 = and  i32 %a1, 240
  %a2 = lshr i32 %sc_hi, 4
  %b2 = and  i32 %a2, 3840
  %a3 = lshr i32 %sc_hi, 16
  %b3 = and  i32 %a3, 61440
  %o0 = or i32 %b0, %b1
  %o1 = or i32 %b2, %b3
  %h32 = or i32 %o0, %o1
  %h16 = trunc i32 %h32 to i16
  %hf  = bitcast i16 %h16 to half
  %f   = fpext half %hf to float
  %fe  = fmul float %f, 1.250000e-01
  ret float %fe
}}

define internal <4 x i32> @w12_pack2_i8(<2 x i32> %lo, <2 x i32> %hi) alwaysinline {{
  %r = shufflevector <2 x i32> %lo, <2 x i32> %hi, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  ret <4 x i32> %r
}}

define internal <8 x i32> @w12_mad_v8i32(<8 x i32> %acc, <8 x i32> %x, i32 %s) alwaysinline {{
  %a0 = extractelement <8 x i32> %acc, i32 0
  %x0 = extractelement <8 x i32> %x,   i32 0
  %p0 = call i32 @llvm.amdgcn.mul.i24(i32 %x0, i32 %s)
  %r0 = add i32 %a0, %p0
  %v0 = insertelement <8 x i32> poison, i32 %r0, i32 0
  %a1 = extractelement <8 x i32> %acc, i32 1
  %x1 = extractelement <8 x i32> %x,   i32 1
  %p1 = call i32 @llvm.amdgcn.mul.i24(i32 %x1, i32 %s)
  %r1 = add i32 %a1, %p1
  %v1 = insertelement <8 x i32> %v0, i32 %r1, i32 1
  %a2 = extractelement <8 x i32> %acc, i32 2
  %x2 = extractelement <8 x i32> %x,   i32 2
  %p2 = call i32 @llvm.amdgcn.mul.i24(i32 %x2, i32 %s)
  %r2 = add i32 %a2, %p2
  %v2 = insertelement <8 x i32> %v1, i32 %r2, i32 2
  %a3 = extractelement <8 x i32> %acc, i32 3
  %x3 = extractelement <8 x i32> %x,   i32 3
  %p3 = call i32 @llvm.amdgcn.mul.i24(i32 %x3, i32 %s)
  %r3 = add i32 %a3, %p3
  %v3 = insertelement <8 x i32> %v2, i32 %r3, i32 3
  %a4 = extractelement <8 x i32> %acc, i32 4
  %x4 = extractelement <8 x i32> %x,   i32 4
  %p4 = call i32 @llvm.amdgcn.mul.i24(i32 %x4, i32 %s)
  %r4 = add i32 %a4, %p4
  %v4 = insertelement <8 x i32> %v3, i32 %r4, i32 4
  %a5 = extractelement <8 x i32> %acc, i32 5
  %x5 = extractelement <8 x i32> %x,   i32 5
  %p5 = call i32 @llvm.amdgcn.mul.i24(i32 %x5, i32 %s)
  %r5 = add i32 %a5, %p5
  %v5 = insertelement <8 x i32> %v4, i32 %r5, i32 5
  %a6 = extractelement <8 x i32> %acc, i32 6
  %x6 = extractelement <8 x i32> %x,   i32 6
  %p6 = call i32 @llvm.amdgcn.mul.i24(i32 %x6, i32 %s)
  %r6 = add i32 %a6, %p6
  %v6 = insertelement <8 x i32> %v5, i32 %r6, i32 6
  %a7 = extractelement <8 x i32> %acc, i32 7
  %x7 = extractelement <8 x i32> %x,   i32 7
  %p7 = call i32 @llvm.amdgcn.mul.i24(i32 %x7, i32 %s)
  %r7 = add i32 %a7, %p7
  %v7 = insertelement <8 x i32> %v6, i32 %r7, i32 7
  ret <8 x i32> %v7
}}

define internal float @w12_swiglu_clamp_f32(float %g, float %u, float %lim) alwaysinline {{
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
  ret float %out
}}
"""


def emit_quant_q8_256() -> str:
    """
    1 wave32 per 256-elem block (4 waves = 128 threads/WG -> 4 blocks/WG).
    Writes:
      dst_i8[B, K] (int8)
      dst_sc[K/256, B] (float, block-major for coalesced WMMA tile loads)
      dst_sum_f16[B, K/32] (half, token-major, 8 contiguous halfs per 256-blk; skipped if write_sum==0)
    """
    ir = IR()
    ir.raw("""
; ============================================================================
; Wave 12C-1: ds41_quant_q8_256_w32
; FP32[B, K] -> x_i8[B, K] + x_sc[K/256, B] + optional x_sum_f16[B, K/32]
; ============================================================================
define amdgpu_kernel void @ds41_quant_q8_256_w32(
    ptr addrspace(1) noalias readonly %src,
    ptr addrspace(1) noalias %dst_i8,
    ptr addrspace(1) noalias %dst_sc,
    ptr addrspace(1) noalias %dst_sum_f16,
    i32 %B, i32 %K, i32 %write_sum) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %nb    = lshr i32 %K, 8
  %tot   = mul i32 %B, %nb
  %blk0  = shl i32 %gid, 2
  %blk   = add i32 %blk0, %wave
  %oob   = icmp uge i32 %blk, %tot
  br i1 %oob, label %done, label %body

body:
  %b     = udiv i32 %blk, %nb
  %bi    = urem i32 %blk, %nb
  %blk64 = zext i32 %blk to i64
  %l64   = zext i32 %lane to i64
  %off0  = shl i64 %blk64, 8
  %base  = add i64 %off0, %l64""")
    for step in (16, 8, 4, 2, 1):
        xr = ir.op(f"xor i32 %lane, {step}")
        ir.raw(f"  %bp{step} = shl i32 {xr}, 2")
    vals = []
    mx = None
    for j in range(8):
        idx = "%base" if j == 0 else ir.op(f"add i64 %base, {j*32}")
        ps = ir.op(f"getelementptr inbounds float, ptr addrspace(1) %src, i64 {idx}")
        v = ir.op(f"load float, ptr addrspace(1) {ps}, align 4")
        vals.append((idx, v))
        av = ir.op(f"call float @llvm.fabs.f32(float {v})")
        mx = av if mx is None else ir.op(f"call float @llvm.maxnum.f32(float {mx}, float {av})")
    for step in (16, 8, 4, 2, 1):
        pm = ir.bperm_f32(f"%bp{step}", mx)
        mx = ir.op(f"call float @llvm.maxnum.f32(float {mx}, float {pm})")
    ir.raw(f"""  %sc  = fdiv float {mx}, 127.0
  %pos = fcmp ogt float {mx}, 0.0
  %irv = fdiv float 127.0, {mx}
  %inv = select i1 %pos, float %irv, float 0.0""")
    for idx, v in vals:
        qf = ir.op(f"fmul float {v}, %inv")
        rf = ir.op(f"call float @llvm.rint.f32(float {qf})")
        c0 = ir.op(f"call float @llvm.maxnum.f32(float {rf}, float -127.0)")
        c1 = ir.op(f"call float @llvm.minnum.f32(float {c0}, float 127.0)")
        qi = ir.op(f"fptosi float {c1} to i8")
        pq = ir.op(f"getelementptr inbounds i8, ptr addrspace(1) %dst_i8, i64 {idx}")
        ir.raw(f"  store i8 {qi}, ptr addrspace(1) {pq}, align 1")
    ir.raw("""  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %st_sc, label %chk_sum

st_sc:
  %bi64 = zext i32 %bi to i64
  %B64  = zext i32 %B to i64
  %b64  = zext i32 %b to i64
  %biB  = mul i64 %bi64, %B64
  %soff = add i64 %biB, %b64
  %psc  = getelementptr inbounds float, ptr addrspace(1) %dst_sc, i64 %soff
  store float %sc, ptr addrspace(1) %psc, align 4
  br label %chk_sum

chk_sum:
  %ws = icmp ne i32 %write_sum, 0
  br i1 %ws, label %do_sum, label %done

do_sum:""")
    svec = "undef"
    for j, (_, v) in enumerate(vals):
        sm = v
        for step in (16, 8, 4, 2, 1):
            ps = ir.bperm_f32(f"%bp{step}", sm)
            sm = ir.op(f"fadd float {sm}, {ps}")
        sh = ir.op(f"fptrunc float {sm} to half")
        svec = ir.op(f"insertelement <8 x half> {svec}, half {sh}, i32 {j}")
    ir.raw(f"""  br i1 %is0, label %st_sum, label %done

st_sum:
  %svec_i = bitcast <8 x half> {svec} to <4 x i32>
  %ps_f16 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %dst_sum_f16, i64 %blk64
  store <4 x i32> %svec_i, ptr addrspace(1) %ps_f16, align 16
  br label %done

done:
  ret void
}}""")
    return ir.text()


def emit_q5k_wmma32_i8(grouped: bool) -> str:
    """
    64 rows x 32 tokens (4 waves x 16 rows, 2 token tiles x 16 tokens) INT8 WMMA.
    - Pure integer sub-block accumulation: acc_i32 += sc_j * wmma_iu8(x_i8, wb_u5)
    - Single WMMA-FP16 per 256-blk for dmin: wmma_f16(x_sum_f16[0..7], mn_f16[0..7])
    - 1 bpermute of x_sc[bi, b] ONCE per 256 elements (16x fewer bpermutes!)
    - Target ~105 VGPRs = 12 waves/SIMD (2x occupancy vs 251 VGPRs!)
    """
    kname = "ds41_gemm_q5k_grp_wmma32_i8_w32" if grouped else "ds41_gemm_q5k_wmma32_i8_w32"
    ir = IR()
    if grouped:
        sig = """    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %x_sum_f16,
    ptr addrspace(1) noalias %y,
    i32 %G, i32 %M_grp, i32 %K_grp, i32 %B, float %scale"""
    else:
        sig = """    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %x_sum_f16,
    ptr addrspace(1) noalias %y,
    i32 %M, i32 %K, i32 %B, float %scale, i32 %add_flag"""

    ir.raw(f"""
; ============================================================================
; Wave 12C v2: {kname} — 64 rows x 32 tokens INT8 WMMA + WMMA-FP16 dmin
; ============================================================================
define amdgpu_kernel void @{kname}(
{sig}) #0 {{
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %l16   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4""")
    if grouped:
        ir.raw("  %M     = mul i32 %G, %M_grp\n  %K     = add i32 %K_grp, 0")
    ir.raw("""  %Mp63  = add i32 %M, 63
  %n_mb  = lshr i32 %Mp63, 6
  %b_wg  = udiv i32 %gid, %n_mb
  %m_wg  = urem i32 %gid, %n_mb
  %b_base = shl i32 %b_wg, 5
  %wgm0  = shl i32 %m_wg, 6
  %wm0   = shl i32 %wave, 4
  %m0    = add i32 %wgm0, %wm0
  %ok_w  = icmp ult i32 %m0, %M
  br i1 %ok_w, label %prep, label %exit

prep:
  %row_raw = add i32 %m0, %l16
  %M_m1    = sub i32 %M, 1
  %row_ok  = icmp ult i32 %row_raw, %M
  %row     = select i1 %row_ok, i32 %row_raw, i32 %M_m1
  %B_m1    = sub i32 %B, 1
  %b0_raw  = add i32 %b_base, %l16
  %b0_ok   = icmp ult i32 %b0_raw, %B
  %b0_cl   = select i1 %b0_ok, i32 %b0_raw, i32 %B_m1
  %b1_raw  = add i32 %b0_raw, 16
  %b1_ok   = icmp ult i32 %b1_raw, %B
  %b1_cl   = select i1 %b1_ok, i32 %b1_raw, i32 %B_m1
  %b0_64   = zext i32 %b0_cl to i64
  %b1_64   = zext i32 %b1_cl to i64
  %nb      = lshr i32 %K, 8
  %nb64    = zext i32 %nb to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %B64     = zext i32 %B to i64
  %row64   = zext i32 %row to i64
  %row_b   = mul i64 %nb64, 176
  %w_off   = mul i64 %row64, %row_b
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off""")
    if grouped:
        ir.raw("""  %g_id    = udiv i32 %row, %M_grp
  %g64     = zext i32 %g_id to i64
  %G64     = zext i32 %G to i64
  %x_row_s = mul i64 %G64, %K64
  %g_xoff  = mul i64 %g64, %K64
  %x0_m    = mul i64 %b0_64, %x_row_s
  %x0_o    = add i64 %x0_m, %g_xoff
  %x0_base = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x0_o
  %x1_m    = mul i64 %b1_64, %x_row_s
  %x1_o    = add i64 %x1_m, %g_xoff
  %x1_base = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x1_o
  %nb_tot  = mul i64 %G64, %nb64
  %g_nboff = mul i64 %g64, %nb64
  %s0_m    = mul i64 %b0_64, %nb_tot
  %s0_o    = add i64 %s0_m, %g_nboff
  %s0_base = getelementptr inbounds <4 x i32>, ptr addrspace(1) %x_sum_f16, i64 %s0_o
  %s1_m    = mul i64 %b1_64, %nb_tot
  %s1_o    = add i64 %s1_m, %g_nboff
  %s1_base = getelementptr inbounds <4 x i32>, ptr addrspace(1) %x_sum_f16, i64 %s1_o""")
    else:
        ir.raw("""  %x0_o    = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x0_o
  %x1_o    = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x1_o
  %g_nboff = add i64 0, 0
  %s0_o    = mul i64 %b0_64, %nb64
  %s0_base = getelementptr inbounds <4 x i32>, ptr addrspace(1) %x_sum_f16, i64 %s0_o
  %s1_o    = mul i64 %b1_64, %nb64
  %s1_base = getelementptr inbounds <4 x i32>, ptr addrspace(1) %x_sum_f16, i64 %s1_o""")
    for r in range(8):
        ir.raw(f"  %bp_t{r} = add i32 %half, {2*r}\n  %bp_a{r} = shl i32 %bp_t{r}, 2")
    ir.raw("""  br label %blk_loop

blk_loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %blk_done ]
  %f0 = phi <8 x float> [ zeroinitializer, %prep ], [ %f0_n, %blk_done ]
  %f1 = phi <8 x float> [ zeroinitializer, %prep ], [ %f1_n, %blk_done ]
  %cbi = icmp ult i32 %bi, %nb
  br i1 %cbi, label %blk_body, label %store_out

blk_body:
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %df   = call float @w8_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmf  = call float @w8_load_f16(ptr addrspace(1) %pdm)
  %ndmf = fneg float %dmf
  %ps0  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %ps1  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %ps2  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %scw0 = load i32, ptr addrspace(1) %ps0, align 4
  %scw1 = load i32, ptr addrspace(1) %ps1, align 4
  %scw2 = load i32, ptr addrspace(1) %ps2, align 4
  %pqh0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pqh1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 32
  %kb64 = shl i64 %bi64, 8""")
    # Unpack all 8 scales (sc_0..7) and 8 mins (mn_0..7) branchlessly from 3 u32 loads!
    sc_regs = []
    mnv = "zeroinitializer"
    for j in range(8):
        if j < 4:
            sh = j * 8
            b0 = ir.op(f"lshr i32 %scw0, {sh}") if sh else "%scw0"
            b1 = ir.op(f"lshr i32 %scw1, {sh}") if sh else "%scw1"
            scj = ir.op(f"and i32 {b0}, 63")
            mnj = ir.op(f"and i32 {b1}, 63")
        else:
            sh = (j - 4) * 8
            b0 = ir.op(f"lshr i32 %scw0, {sh}") if sh else "%scw0"
            b1 = ir.op(f"lshr i32 %scw1, {sh}") if sh else "%scw1"
            b2 = ir.op(f"lshr i32 %scw2, {sh}") if sh else "%scw2"
            slo = ir.op(f"and i32 {b2}, 15")
            shi = ir.op(f"and i32 {b0}, 192")
            shi = ir.op(f"lshr i32 {shi}, 2")
            scj = ir.op(f"or i32 {slo}, {shi}")
            mlo = ir.op(f"lshr i32 {b2}, 4")
            mlo = ir.op(f"and i32 {mlo}, 15")
            mhi = ir.op(f"and i32 {b1}, 192")
            mhi = ir.op(f"lshr i32 {mhi}, 2")
            mnj = ir.op(f"or i32 {mlo}, {mhi}")
        sc_regs.append(scj)
        mnh = ir.op(f"uitofp i32 {mnj} to half")
        mnv = ir.op(f"insertelement <16 x half> {mnv}, half {mnh}, i32 {j}")
    ir.raw(f"  %mnv = bitcast <16 x half> {mnv} to <16 x half>")
    q_regs = ["zeroinitializer", "zeroinitializer"]
    for j in range(8):
        g = j >> 1
        qs_sh = (j & 1) * 4
        qso = 48 + g * 32
        pqs0 = ir.op(f"getelementptr inbounds i8, ptr addrspace(1) %blk, i64 {qso}")
        pqs1 = ir.op(f"getelementptr inbounds i8, ptr addrspace(1) {pqs0}, i64 16")
        wb0 = ir.op(f"call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) {pqs0}, ptr addrspace(1) %pqh0, i32 {qs_sh}, i32 {j})")
        wb1 = ir.op(f"call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) {pqs1}, ptr addrspace(1) %pqh1, i32 {qs_sh}, i32 {j})")
        k_off = "%kb64" if j == 0 else ir.op(f"add i64 %kb64, {j*32}")
        for t in range(2):
            pxa = ir.op(f"getelementptr inbounds i8, ptr addrspace(1) %x{t}_base, i64 {k_off}")
            pxb = ir.op(f"getelementptr inbounds i8, ptr addrspace(1) {pxa}, i64 16")
            xaa = ir.op(f"load <4 x i32>, ptr addrspace(1) {pxa}, align 16")
            xab = ir.op(f"load <4 x i32>, ptr addrspace(1) {pxb}, align 16")
            aq0 = ir.op(f"call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> {xaa}, i1 false, <4 x i32> {wb0}, <8 x i32> zeroinitializer, i1 false)")
            aq  = ir.op(f"call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> {xab}, i1 false, <4 x i32> {wb1}, <8 x i32> {aq0}, i1 false)")
            q_regs[t] = ir.op(f"call <8 x i32> @w12_mad_v8i32(<8 x i32> {q_regs[t]}, <8 x i32> {aq}, i32 {sc_regs[j]})")
    ir.raw(f"""  %q0 = bitcast <8 x i32> {q_regs[0]} to <8 x i32>
  %q1 = bitcast <8 x i32> {q_regs[1]} to <8 x i32>
  br label %blk_done

blk_done:
  %bi_g = add i64 %g_nboff, %bi64
  %bi_r = mul i64 %bi_g, %B64""")
    for t in range(2):
        psv = ir.op(f"getelementptr inbounds <4 x i32>, ptr addrspace(1) %s{t}_base, i64 %bi64")
        svi = ir.op(f"load <4 x i32>, ptr addrspace(1) {psv}, align 16")
        svh = ir.op(f"bitcast <4 x i32> {svi} to <8 x half>")
        sv16 = ir.op(f"shufflevector <8 x half> {svh}, <8 x half> zeroinitializer, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>")
        mdot = ir.op(f"call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> {sv16}, <16 x half> %mnv, <8 x float> zeroinitializer)")
        sc_i = ir.op(f"add i64 %bi_r, %b{t}_64")
        pxs = ir.op(f"getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 {sc_i}")
        xsl = ir.op(f"load float, ptr addrspace(1) {pxs}, align 4")
        xsb = ir.op(f"bitcast float {xsl} to i32")
        fv = f"%f{t}"
        for r in range(8):
            xsr = ir.bperm_i32_to_f32(f"%bp_a{r}", xsb)
            qi = ir.op(f"extractelement <8 x i32> %q{t}, i32 {r}")
            qf = ir.op(f"sitofp i32 {qi} to float")
            sc = ir.op(f"fmul float {xsr}, %df")
            fo = ir.op(f"extractelement <8 x float> {fv}, i32 {r}")
            t1 = ir.op(f"call float @llvm.fma.f32(float {sc}, float {qf}, float {fo})")
            mr = ir.op(f"extractelement <8 x float> {mdot}, i32 {r}")
            t2 = ir.op(f"call float @llvm.fma.f32(float %ndmf, float {mr}, float {t1})")
            fv = ir.op(f"insertelement <8 x float> {fv}, float {t2}, i32 {r}")
        ir.raw(f"  %f{t}_n = bitcast <8 x float> {fv} to <8 x float>")
    ir.raw("""  %bi_n = add i32 %bi, 1
  br label %blk_loop

store_out:
  br i1 %row_ok, label %do_store, label %exit

do_store:""")
    if not grouped:
        ir.raw("  %do_add = icmp ne i32 %add_flag, 0")
    ir.raw("  %b_h0 = add i32 %b_base, %half\n  %b_h1 = add i32 %b_h0, 16")
    for t in range(2):
        for r in range(8):
            idx = t * 8 + r
            ir.raw(f"""  %yb{idx} = add i32 %b_h{t}, {2*r}
  %ok{idx} = icmp ult i32 %yb{idx}, %B
  br i1 %ok{idx}, label %st{idx}, label %nx{idx}
st{idx}:
  %fe{idx} = extractelement <8 x float> %f{t}, i32 {r}
  %yv{idx} = fmul float %fe{idx}, %scale
  %yb64_{idx} = zext i32 %yb{idx} to i64
  %ym_{idx} = mul i64 %yb64_{idx}, %M64
  %yi_{idx} = add i64 %ym_{idx}, %row64
  %yp{idx} = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_{idx}""")
            if grouped:
                ir.raw(f"  store float %yv{idx}, ptr addrspace(1) %yp{idx}, align 4\n  br label %nx{idx}")
            else:
                ir.raw(f"""  br i1 %do_add, label %st{idx}_a, label %st{idx}_w
st{idx}_a:
  %yo{idx} = load float, ptr addrspace(1) %yp{idx}, align 4
  %ys{idx} = fadd float %yo{idx}, %yv{idx}
  store float %ys{idx}, ptr addrspace(1) %yp{idx}, align 4
  br label %nx{idx}
st{idx}_w:
  store float %yv{idx}, ptr addrspace(1) %yp{idx}, align 4
  br label %nx{idx}""")
            ir.raw(f"nx{idx}:")
    ir.raw("  br label %exit\n\nexit:\n  ret void\n}")
    return ir.text()


def emit_lds_load_ir(ir: IR, variant: str, lds_sym: str, lds_sz: int):
    if variant == "iq1m":
        # Direct L1/L2 global read of 16 KB iq1s_grid (zero 16 KB LDS preload overhead per WG!)
        ir.raw("  %grid_glb = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 6144")
    elif variant == "iq2xxs":
        ir.raw(f"""  %ks_glb = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 69824
  %tid64  = zext i32 %tid to i64
  %t128   = add i64 %tid64, 128
  %t256   = add i64 %tid64, 256
  %pg0    = getelementptr inbounds <2 x i32>, ptr addrspace(1) %luts, i64 %tid64
  %pg1    = getelementptr inbounds <2 x i32>, ptr addrspace(1) %luts, i64 %t128
  %pk0    = getelementptr inbounds <2 x i32>, ptr addrspace(1) %ks_glb, i64 %tid64
  %vg0    = load <2 x i32>, ptr addrspace(1) %pg0, align 8
  %vg1    = load <2 x i32>, ptr addrspace(1) %pg1, align 8
  %vk0    = load <2 x i32>, ptr addrspace(1) %pk0, align 8
  %dg0    = getelementptr inbounds [{lds_sz} x <2 x i32>], ptr addrspace(3) @{lds_sym}, i64 0, i64 %tid64
  %dg1    = getelementptr inbounds [{lds_sz} x <2 x i32>], ptr addrspace(3) @{lds_sym}, i64 0, i64 %t128
  %dk0    = getelementptr inbounds [{lds_sz} x <2 x i32>], ptr addrspace(3) @{lds_sym}, i64 0, i64 %t256
  store <2 x i32> %vg0, ptr addrspace(3) %dg0, align 8
  store <2 x i32> %vg1, ptr addrspace(3) %dg1, align 8
  store <2 x i32> %vk0, ptr addrspace(3) %dk0, align 8
  call void @llvm.amdgcn.s.barrier()""")
    else:
        ir.raw("""  %grid_glb = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 2048
  %ks_glb   = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 69824
  %tid64    = zext i32 %tid to i64""")
        for k in range(4):
            idx = "%tid64" if k == 0 else ir.op(f"add i64 %tid64, {k*128}")
            pg = ir.op(f"getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 {idx}")
            vg = ir.op(f"load <2 x i32>, ptr addrspace(1) {pg}, align 8")
            dg = ir.op(f"getelementptr inbounds [{lds_sz} x <2 x i32>], ptr addrspace(3) @{lds_sym}, i64 0, i64 {idx}")
            ir.raw(f"  store <2 x i32> {vg}, ptr addrspace(3) {dg}, align 8")
        t512 = ir.op("add i64 %tid64, 512")
        pk = ir.op("getelementptr inbounds <2 x i32>, ptr addrspace(1) %ks_glb, i64 %tid64")
        vk = ir.op(f"load <2 x i32>, ptr addrspace(1) {pk}, align 8")
        dk = ir.op(f"getelementptr inbounds [{lds_sz} x <2 x i32>], ptr addrspace(3) @{lds_sym}, i64 0, i64 {t512}")
        ir.raw(f"  store <2 x i32> {vk}, ptr addrspace(3) {dk}, align 8\n  call void @llvm.amdgcn.s.barrier()")


def emit_iq2_dequant_int(ir: IR, variant: str, lds_sym: str, lds_sz: int, blk_ptr: str, ib64: str, sc_lo: str = "", sc_hi: str = ""):
    """Returns (wb0, wb1, s0_i32, s1_i32) where real scale = d * 0.125 * s_i32."""
    if variant == "iq1m":
        ib32 = ir.op(f"trunc i64 {ib64} to i32")
        ib4 = ir.op(f"shl i64 {ib64}, 2")
        ib2 = ir.op(f"shl i64 {ib64}, 1")
        qho = ir.op(f"add i64 {ib2}, 32")
        pqs = ir.op(f"getelementptr inbounds i8, ptr addrspace(1) {blk_ptr}, i64 {ib4}")
        pqh = ir.op(f"getelementptr inbounds i8, ptr addrspace(1) {blk_ptr}, i64 {qho}")
        qsv = ir.op(f"load i32, ptr addrspace(1) {pqs}, align 2")
        qh16 = ir.op(f"load i16, ptr addrspace(1) {pqh}, align 2")
        qhv = ir.op(f"zext i16 {qh16} to i32")
        use_hi = ir.op(f"icmp uge i32 {ib32}, 4")
        scw = ir.op(f"select i1 {use_hi}, i32 {sc_hi}, i32 {sc_lo}")
        ib_b1 = ir.op(f"and i32 {ib32}, 2")
        sh16 = ir.op(f"shl i32 {ib_b1}, 3")
        sc16 = ir.op(f"lshr i32 {scw}, {sh16}")
        ib_b0 = ir.op(f"and i32 {ib32}, 1")
        sh6 = ir.op(f"mul i32 {ib_b0}, 6")
        sc_ib = ir.op(f"lshr i32 {sc16}, {sh6}")
        r0 = ir.op(f"and i32 {sc_ib}, 7")
        r0_2 = ir.op(f"shl i32 {r0}, 1")
        s0 = ir.op(f"or i32 {r0_2}, 1")
        r1a = ir.op(f"lshr i32 {sc_ib}, 3")
        r1 = ir.op(f"and i32 {r1a}, 7")
        r1_2 = ir.op(f"shl i32 {r1}, 1")
        s1 = ir.op(f"or i32 {r1_2}, 1")
        q0 = ir.op(f"and i32 {qsv}, 255")
        h0a = ir.op(f"and i32 {qhv}, 7")
        h0 = ir.op(f"shl i32 {h0a}, 8")
        i0 = ir.op(f"or i32 {q0}, {h0}")
        n0a = ir.op(f"and i32 {qhv}, 8")
        n0 = ir.op(f"icmp ne i32 {n0a}, 0")

        q1a = ir.op(f"lshr i32 {qsv}, 8")
        q1 = ir.op(f"and i32 {q1a}, 255")
        h1a = ir.op(f"and i32 {qhv}, 112")
        h1 = ir.op(f"shl i32 {h1a}, 4")
        i1 = ir.op(f"or i32 {q1}, {h1}")
        n1a = ir.op(f"and i32 {qhv}, 128")
        n1 = ir.op(f"icmp ne i32 {n1a}, 0")

        q2a = ir.op(f"lshr i32 {qsv}, 16")
        q2 = ir.op(f"and i32 {q2a}, 255")
        h2 = ir.op(f"and i32 {qhv}, 1792")
        i2 = ir.op(f"or i32 {q2}, {h2}")
        n2a = ir.op(f"and i32 {qhv}, 2048")
        n2 = ir.op(f"icmp ne i32 {n2a}, 0")

        q3 = ir.op(f"lshr i32 {qsv}, 24")
        h3a = ir.op(f"lshr i32 {qhv}, 4")
        h3 = ir.op(f"and i32 {h3a}, 1792")
        i3 = ir.op(f"or i32 {q3}, {h3}")
        n3a = ir.op(f"and i32 {qhv}, 32768")
        n3 = ir.op(f"icmp ne i32 {n3a}, 0")

        ws = []
        for idx_r, neg_r in ((i0, n0), (i1, n1), (i2, n2), (i3, n3)):
            idx64 = ir.op(f"zext i32 {idx_r} to i64")
            pg = ir.op(f"getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 {idx64}")
            gr = ir.op(f"load <2 x i32>, ptr addrspace(1) {pg}, align 8")
            ws.append(ir.op(f"call <2 x i32> @w12_iq1m_i8_8(<2 x i32> {gr}, i1 {neg_r})"))
        wb0 = ir.op(f"call <4 x i32> @w12_pack2_i8(<2 x i32> {ws[0]}, <2 x i32> {ws[1]})")
        wb1 = ir.op(f"call <4 x i32> @w12_pack2_i8(<2 x i32> {ws[2]}, <2 x i32> {ws[3]})")
        return wb0, wb1, s0, s1
    ib8 = ir.op(f"shl i64 {ib64}, 3")
    qo = ir.op(f"add i64 {ib8}, 2")
    pq8 = ir.op(f"getelementptr inbounds i8, ptr addrspace(1) {blk_ptr}, i64 {qo}")
    qv = ir.op(f"load <2 x i32>, ptr addrspace(1) {pq8}, align 2")
    q0 = ir.op(f"extractelement <2 x i32> {qv}, i32 0")
    q1 = ir.op(f"extractelement <2 x i32> {qv}, i32 1")
    ws = []
    if variant == "iq2xxs":
        scr = ir.op(f"lshr i32 {q1}, 28")
        scr2 = ir.op(f"shl i32 {scr}, 1")
        s0 = ir.op(f"or i32 {scr2}, 1")
        s1 = s0
        for j in range(4):
            gi = ir.op(f"lshr i32 {q0}, {j*8}") if j > 0 else q0
            gi = ir.op(f"and i32 {gi}, 255") if j < 3 else gi
            si = ir.op(f"lshr i32 {q1}, {j*7}") if j > 0 else q1
            si = ir.op(f"and i32 {si}, 127")
            gi64 = ir.op(f"zext i32 {gi} to i64")
            si64 = ir.op(f"zext i32 {si} to i64")
            sk = ir.op(f"add i64 {si64}, 256")
            pg = ir.op(f"getelementptr inbounds [{lds_sz} x <2 x i32>], ptr addrspace(3) @{lds_sym}, i64 0, i64 {gi64}")
            pm = ir.op(f"getelementptr inbounds [{lds_sz} x <2 x i32>], ptr addrspace(3) @{lds_sym}, i64 0, i64 {sk}")
            gr = ir.op(f"load <2 x i32>, ptr addrspace(3) {pg}, align 8")
            sm = ir.op(f"load <2 x i32>, ptr addrspace(3) {pm}, align 8")
            ws.append(ir.op(f"call <2 x i32> @w12_sign_i8_8(<2 x i32> {gr}, <2 x i32> {sm})"))
    else:
        sco = ir.op(f"add i64 {ib64}, 66")
        psc = ir.op(f"getelementptr inbounds i8, ptr addrspace(1) {blk_ptr}, i64 {sco}")
        scb = ir.op(f"load i8, ptr addrspace(1) {psc}, align 1")
        sc32 = ir.op(f"zext i8 {scb} to i32")
        scl = ir.op(f"and i32 {sc32}, 15")
        sch = ir.op(f"lshr i32 {sc32}, 4")
        scl2 = ir.op(f"shl i32 {scl}, 1")
        sch2 = ir.op(f"shl i32 {sch}, 1")
        s0 = ir.op(f"or i32 {scl2}, 1")
        s1 = ir.op(f"or i32 {sch2}, 1")
        words = [
            ir.op(f"and i32 {q0}, 65535"),
            ir.op(f"lshr i32 {q0}, 16"),
            ir.op(f"and i32 {q1}, 65535"),
            ir.op(f"lshr i32 {q1}, 16"),
        ]
        for w in words:
            gi = ir.op(f"and i32 {w}, 511")
            si = ir.op(f"lshr i32 {w}, 9")
            gi64 = ir.op(f"zext i32 {gi} to i64")
            si64 = ir.op(f"zext i32 {si} to i64")
            sk = ir.op(f"add i64 {si64}, 512")
            pg = ir.op(f"getelementptr inbounds [{lds_sz} x <2 x i32>], ptr addrspace(3) @{lds_sym}, i64 0, i64 {gi64}")
            pm = ir.op(f"getelementptr inbounds [{lds_sz} x <2 x i32>], ptr addrspace(3) @{lds_sym}, i64 0, i64 {sk}")
            gr = ir.op(f"load <2 x i32>, ptr addrspace(3) {pg}, align 8")
            sm = ir.op(f"load <2 x i32>, ptr addrspace(3) {pm}, align 8")
            ws.append(ir.op(f"call <2 x i32> @w12_sign_i8_8(<2 x i32> {gr}, <2 x i32> {sm})"))
    wb0 = ir.op(f"call <4 x i32> @w12_pack2_i8(<2 x i32> {ws[0]}, <2 x i32> {ws[1]})")
    wb1 = ir.op(f"call <4 x i32> @w12_pack2_i8(<2 x i32> {ws[2]}, <2 x i32> {ws[3]})")
    return wb0, wb1, s0, s1


def emit_moe_gu_i8(variant: str) -> str:
    """
    Mega-MoE GU+SwiGLU INT8 WMMA:
      - Reads Q8_256 x_i8[B_tot, K] + x_sc[K/256, B_tot]
      - Pure i32 sub-block accumulation across all ib=0..7 (8x fewer bpermute/FP ops!)
      - Sequential Wg then Wu dequant to cut VGPR pressure!
      - Writes Q8_64 mid_i8[32, M] + mid_sc[M/64, 32] (reusing LUT LDS for 4-wave max reduction!)
    """
    kname = f"ds41_moe_gu_swiglu_{variant}_wmma32_i8_w32"
    lds_sym = "w12_gu_iq1m_lds" if variant == "iq1m" else ("w12_gu_iq2_lds" if variant == "iq2xxs" else "w12_gu_iq2xs_lds")
    lds_sz = 2048 if variant == "iq1m" else (384 if variant == "iq2xxs" else 640)
    blk_bytes = 56 if variant == "iq1m" else (66 if variant == "iq2xxs" else 74)
    ir = IR()
    ir.raw(f"""
; ============================================================================
; Wave 12C v2: {kname} — Mega-MoE {variant.upper()} GU+SwiGLU (Q8_256 -> Q8_64)
; ============================================================================
define amdgpu_kernel void @{kname}(
    ptr addrspace(1) noalias readonly %descs,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_mblocks, i32 %B_tot, float %clamp_lim) #0 {{
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()""")
    emit_lds_load_ir(ir, variant, lds_sym, lds_sz)
    ir.raw(f"""  %tile = udiv i32 %gid, %n_mblocks
  %mblk = urem i32 %gid, %n_mblocks
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %wgm0 = shl i32 %mblk, 6
  %wm0  = shl i32 %wave, 4
  %m0   = add i32 %wgm0, %wm0
  %ok_w = icmp ult i32 %m0, %M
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
  %B_tot64 = zext i32 %B_tot to i64
  %row64   = zext i32 %row to i64
  %row_b   = mul i64 %nb64, {blk_bytes}
  %w_off   = mul i64 %row64, %row_b
  %wg_base = getelementptr inbounds i8, ptr addrspace(1) %Wg, i64 %w_off
  %wu_base = getelementptr inbounds i8, ptr addrspace(1) %Wu, i64 %w_off
  %x0_off  = mul i64 %t0_64, %K64
  %x0_base = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x0_off
  %x1_off  = mul i64 %t1_64, %K64
  %x1_base = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x1_off
  %m32_off = shl i64 %M64, 5
  %mid_sc  = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %m32_off
  %mblk64  = zext i32 %mblk to i64
  %m64_sc_off = shl i64 %mblk64, 5
  %is_c0   = icmp eq i32 %l16, 0
  %is_w0   = icmp eq i32 %wave, 0
  %is_w0c0 = and i1 %is_w0, %is_c0
  %w32     = shl i32 %wave, 5
  %hx8     = xor i32 %lane, 8
  %hp_x8   = shl i32 %hx8, 2
  %hx4     = xor i32 %lane, 4
  %hp_x4   = shl i32 %hx4, 2
  %hx2     = xor i32 %lane, 2
  %hp_x2   = shl i32 %hx2, 2
  %hx1     = xor i32 %lane, 1
  %hp_x1   = shl i32 %hx1, 2""")
    for r in range(8):
        ir.raw(f"  %bp_t{r} = add i32 %half, {2*r}\n  %bp_a{r} = shl i32 %bp_t{r}, 2")
    ir.raw("  br i1 %has_hi, label %bloop_hi, label %bloop_lo")

    for hi in (True, False):
        sfx = "hi" if hi else "lo"
        n_tiles = 2 if hi else 1
        ir.raw(f"\nbloop_{sfx}:\n  %bi_{sfx} = phi i32 [ 0, %entry ], [ %bi_{sfx}_n, %bloop_{sfx}_end ]")
        for t in range(n_tiles):
            for kind in ("g", "u"):
                ir.raw(f"  %f{kind}{t}_{sfx} = phi <8 x float> [ zeroinitializer, %entry ], [ %f{kind}{t}_{sfx}_n, %bloop_{sfx}_end ]")
        ir.raw(f"""  %cbi_{sfx} = icmp ult i32 %bi_{sfx}, %nb
  br i1 %cbi_{sfx}, label %bbody_{sfx}, label %store_{sfx}

bbody_{sfx}:
  %bi64_{sfx} = zext i32 %bi_{sfx} to i64
  %boff_{sfx} = mul i64 %bi64_{sfx}, {blk_bytes}
  %blkg_{sfx} = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff_{sfx}
  %blku_{sfx} = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff_{sfx}
  %kb64_{sfx} = shl i64 %bi64_{sfx}, 8
  %px0b_{sfx} = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %kb64_{sfx}""")
        if hi:
            ir.raw(f"  %px1b_{sfx} = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %kb64_{sfx}")
        if variant == "iq1m":
            ir.raw(f"""  %pgsc_{sfx} = getelementptr inbounds i8, ptr addrspace(1) %blkg_{sfx}, i64 48
  %gscv_{sfx} = load <2 x i32>, ptr addrspace(1) %pgsc_{sfx}, align 2
  %gscl_{sfx} = extractelement <2 x i32> %gscv_{sfx}, i32 0
  %gsch_{sfx} = extractelement <2 x i32> %gscv_{sfx}, i32 1
  %gd_{sfx}   = call float @w12_iq1m_d(i32 %gscl_{sfx}, i32 %gsch_{sfx})
  %pusc_{sfx} = getelementptr inbounds i8, ptr addrspace(1) %blku_{sfx}, i64 48
  %uscv_{sfx} = load <2 x i32>, ptr addrspace(1) %pusc_{sfx}, align 2
  %uscl_{sfx} = extractelement <2 x i32> %uscv_{sfx}, i32 0
  %usch_{sfx} = extractelement <2 x i32> %uscv_{sfx}, i32 1
  %ud_{sfx}   = call float @w12_iq1m_d(i32 %uscl_{sfx}, i32 %usch_{sfx})""")
        else:
            ir.raw(f"""  %gd0_{sfx} = call float @w4_load_f16(ptr addrspace(1) %blkg_{sfx})
  %ud0_{sfx} = call float @w4_load_f16(ptr addrspace(1) %blku_{sfx})
  %gd_{sfx}  = fmul float %gd0_{sfx}, 1.250000e-01
  %ud_{sfx}  = fmul float %ud0_{sfx}, 1.250000e-01""")
        ir.raw(f"""  br label %sloop_{sfx}

sloop_{sfx}:
  %ib_{sfx} = phi i32 [ 0, %bbody_{sfx} ], [ %ib_{sfx}_n, %sloop_{sfx} ]""")
        for t in range(n_tiles):
            for kind in ("g", "u"):
                ir.raw(f"  %i{kind}{t}_{sfx} = phi <8 x i32> [ zeroinitializer, %bbody_{sfx} ], [ %i{kind}{t}_{sfx}_n, %sloop_{sfx} ]")
        ir.raw(f"""  %ib64_{sfx} = zext i32 %ib_{sfx} to i64
  %k0_{sfx}   = shl i64 %ib64_{sfx}, 5""")
        # Load activations ONCE for both Wg and Wu!
        x_regs = []
        for t in range(n_tiles):
            pxa = ir.op(f"getelementptr inbounds i8, ptr addrspace(1) %px{t}b_{sfx}, i64 %k0_{sfx}")
            pxb = ir.op(f"getelementptr inbounds i8, ptr addrspace(1) {pxa}, i64 16")
            xaa = ir.op(f"load <4 x i32>, ptr addrspace(1) {pxa}, align 16")
            xab = ir.op(f"load <4 x i32>, ptr addrspace(1) {pxb}, align 16")
            x_regs.append((xaa, xab))
        # Sequential Wg then Wu so weight registers don't overlap!
        for kind, blk_p in (("g", f"%blkg_{sfx}"), ("u", f"%blku_{sfx}")):
            sc_l = f"%{kind}scl_{sfx}" if variant == "iq1m" else ""
            sc_h = f"%{kind}sch_{sfx}" if variant == "iq1m" else ""
            wb0, wb1, s0, s1 = emit_iq2_dequant_int(ir, variant, lds_sym, lds_sz, blk_p, f"%ib64_{sfx}", sc_l, sc_h)
            for t in range(n_tiles):
                xaa, xab = x_regs[t]
                if variant == "iq2xxs":
                    a0 = ir.op(f"call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> {xaa}, i1 true, <4 x i32> {wb0}, <8 x i32> zeroinitializer, i1 false)")
                    a1 = ir.op(f"call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> {xab}, i1 true, <4 x i32> {wb1}, <8 x i32> {a0}, i1 false)")
                    ir.raw(f"  %i{kind}{t}_{sfx}_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %i{kind}{t}_{sfx}, <8 x i32> {a1}, i32 {s0})")
                else:
                    a0 = ir.op(f"call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> {xaa}, i1 true, <4 x i32> {wb0}, <8 x i32> zeroinitializer, i1 false)")
                    a1 = ir.op(f"call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> {xab}, i1 true, <4 x i32> {wb1}, <8 x i32> zeroinitializer, i1 false)")
                    m0 = ir.op(f"call <8 x i32> @w12_mad_v8i32(<8 x i32> %i{kind}{t}_{sfx}, <8 x i32> {a0}, i32 {s0})")
                    ir.raw(f"  %i{kind}{t}_{sfx}_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> {m0}, <8 x i32> {a1}, i32 {s1})")
        ir.raw(f"""  %ib_{sfx}_n = add i32 %ib_{sfx}, 1
  %ib_{sfx}_c = icmp ult i32 %ib_{sfx}_n, 8
  br i1 %ib_{sfx}_c, label %sloop_{sfx}, label %bloop_{sfx}_end

bloop_{sfx}_end:
  %bi_r_{sfx} = mul i64 %bi64_{sfx}, %B_tot64""")
        for t in range(n_tiles):
            xsi = ir.op(f"add i64 %bi_r_{sfx}, %t{t}_64")
            pxs = ir.op(f"getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 {xsi}")
            xsl = ir.op(f"load float, ptr addrspace(1) {pxs}, align 4")
            xsb = ir.op(f"bitcast float {xsl} to i32")
            xs_rs = [ir.bperm_i32_to_f32(f"%bp_a{r}", xsb) for r in range(8)]
            for kind, d_reg in (("g", f"%gd_{sfx}"), ("u", f"%ud_{sfx}")):
                fv = f"%f{kind}{t}_{sfx}"
                for r in range(8):
                    qi = ir.op(f"extractelement <8 x i32> %i{kind}{t}_{sfx}_n, i32 {r}")
                    qf = ir.op(f"sitofp i32 {qi} to float")
                    sc = ir.op(f"fmul float {xs_rs[r]}, {d_reg}")
                    fo = ir.op(f"extractelement <8 x float> {fv}, i32 {r}")
                    fn = ir.op(f"call float @llvm.fma.f32(float {sc}, float {qf}, float {fo})")
                    fv = ir.op(f"insertelement <8 x float> {fv}, float {fn}, i32 {r}")
                ir.raw(f"  %f{kind}{t}_{sfx}_n = bitcast <8 x float> {fv} to <8 x float>")
        ir.raw(f"""  %bi_{sfx}_n = add i32 %bi_{sfx}, 1
  br label %bloop_{sfx}

store_{sfx}:
  ; Barrier before reusing LUT LDS as 4x32 float max-reduction scratch!
  call void @llvm.amdgcn.s.barrier()""")
        # Pass 1: compute SwiGLU for all outputs in registers, reduce 16-lane max, write to LDS[wave*32 + ob]
        sv_regs = []
        for t in range(n_tiles):
            for r in range(8):
                ge = ir.op(f"extractelement <8 x float> %fg{t}_{sfx}, i32 {r}")
                ue = ir.op(f"extractelement <8 x float> %fu{t}_{sfx}, i32 {r}")
                sv = ir.op(f"call float @w12_swiglu_clamp_f32(float {ge}, float {ue}, float %clamp_lim)")
                sa = ir.op(f"call float @llvm.fabs.f32(float {sv})")
                mx = sa
                for hp in ("%hp_x8", "%hp_x4", "%hp_x2", "%hp_x1"):
                    pm = ir.bperm_f32(hp, mx)
                    mx = ir.op(f"call float @llvm.maxnum.f32(float {mx}, float {pm})")
                ob = ir.op(f"add i32 %half, {t*16 + 2*r}")
                sv_regs.append((t, r, sv, ob))
                ir.raw(f"  br i1 %is_c0, label %wmx_{t}_{r}_{sfx}, label %wmx_n_{t}_{r}_{sfx}\nwmx_{t}_{r}_{sfx}:")
                li = ir.op(f"add i32 %w32, {ob}")
                li64 = ir.op(f"zext i32 {li} to i64")
                pl = ir.op(f"getelementptr inbounds float, ptr addrspace(3) @{lds_sym}, i64 {li64}")
                ir.raw(f"  store float {mx}, ptr addrspace(3) {pl}, align 4\n  br label %wmx_n_{t}_{r}_{sfx}\nwmx_n_{t}_{r}_{sfx}:")
        ir.raw("  call void @llvm.amdgcn.s.barrier()")
        # Pass 2: each lane reads 4-wave max from LDS, quantizes to i8, stores mid_i8 & mid_sc (Q8_64)!
        for t, r, sv, ob in sv_regs:
            ir.raw(f"  %ok_{t}_{r}_{sfx} = icmp ult i32 {ob}, %B\n  br i1 %ok_{t}_{r}_{sfx}, label %st_{t}_{r}_{sfx}, label %nx_{t}_{r}_{sfx}\nst_{t}_{r}_{sfx}:")
            ob64 = ir.op(f"zext i32 {ob} to i64")
            p0 = ir.op(f"getelementptr inbounds float, ptr addrspace(3) @{lds_sym}, i64 {ob64}")
            m0 = ir.op(f"load float, ptr addrspace(3) {p0}, align 4")
            mx64 = m0
            for w in (1, 2, 3):
                iw = ir.op(f"add i64 {ob64}, {w*32}")
                pw = ir.op(f"getelementptr inbounds float, ptr addrspace(3) @{lds_sym}, i64 {iw}")
                mw = ir.op(f"load float, ptr addrspace(3) {pw}, align 4")
                mx64 = ir.op(f"call float @llvm.maxnum.f32(float {mx64}, float {mw})")
            sc = ir.op(f"fdiv float {mx64}, 127.0")
            pos = ir.op(f"fcmp ogt float {mx64}, 0.0")
            irv = ir.op(f"fdiv float 127.0, {mx64}")
            inv = ir.op(f"select i1 {pos}, float {irv}, float 0.0")
            qf = ir.op(f"fmul float {sv}, {inv}")
            rf = ir.op(f"call float @llvm.rint.f32(float {qf})")
            c0 = ir.op(f"call float @llvm.maxnum.f32(float {rf}, float -127.0)")
            c1 = ir.op(f"call float @llvm.minnum.f32(float {c0}, float 127.0)")
            qi = ir.op(f"fptosi float {c1} to i8")
            ir.raw(f"  br i1 %row_ok, label %sq_{t}_{r}_{sfx}, label %scchk_{t}_{r}_{sfx}\nsq_{t}_{r}_{sfx}:")
            bm = ir.op(f"mul i64 {ob64}, %M64")
            bio = ir.op(f"add i64 {bm}, %row64")
            pq = ir.op(f"getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 {bio}")
            ir.raw(f"  store i8 {qi}, ptr addrspace(1) {pq}, align 1\n  br label %scchk_{t}_{r}_{sfx}\nscchk_{t}_{r}_{sfx}:\n  br i1 %is_w0c0, label %sm_{t}_{r}_{sfx}, label %nx_{t}_{r}_{sfx}\nsm_{t}_{r}_{sfx}:")
            so = ir.op(f"add i64 %m64_sc_off, {ob64}")
            ps = ir.op(f"getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 {so}")
            ir.raw(f"  store float {sc}, ptr addrspace(1) {ps}, align 4\n  br label %nx_{t}_{r}_{sfx}\nnx_{t}_{r}_{sfx}:")
        ir.raw("  br label %exit")
    ir.raw("\nexit:\n  ret void\n}")
    return ir.text()


def emit_moe_dn_i8(variant: str) -> str:
    """
    Mega-MoE Down+Scatter INT8 WMMA from Q8_64:
      - Reads mid_i8[32, K] + mid_sc[K/64, 32]
      - Accumulates 64-elem groups (2 sub-blocks = 4 WMMAs!) in pure i32 before 1 bpermute/FP scale!
    """
    kname = f"ds41_moe_dn_scatter_{variant}_wmma32_i8_w32"
    lds_sym = "w12_dn_iq1m_lds" if variant == "iq1m" else ("w12_dn_iq2_lds" if variant == "iq2xxs" else "w12_dn_iq2xs_lds")
    lds_sz = 2048 if variant == "iq1m" else (384 if variant == "iq2xxs" else 640)
    blk_bytes = 56 if variant == "iq1m" else (66 if variant == "iq2xxs" else 74)
    ir = IR()
    ir.raw(f"""
; ============================================================================
; Wave 12C v2: {kname} — Mega-MoE {variant.upper()} Down+Scatter (Q8_64 -> FP32)
; ============================================================================
define amdgpu_kernel void @{kname}(
    ptr addrspace(1) noalias readonly %descs,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_mblocks) #0 {{
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()""")
    emit_lds_load_ir(ir, variant, lds_sym, lds_sz)
    ir.raw(f"""  %tile = udiv i32 %gid, %n_mblocks
  %mblk = urem i32 %gid, %n_mblocks
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %wgm0 = shl i32 %mblk, 6
  %wm0  = shl i32 %wave, 4
  %m0   = add i32 %wgm0, %wm0
  %ok_w = icmp ult i32 %m0, %M
  br i1 %ok_w, label %prep, label %exit

prep:
  %tile64  = zext i32 %tile to i64
  %doff    = mul i64 %tile64, 48
  %dp      = getelementptr inbounds i8, ptr addrspace(1) %descs, i64 %doff
  %wd_u64  = load i64, ptr addrspace(1) %dp, align 8
  %dp_m    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 8
  %mi_u64  = load i64, ptr addrspace(1) %dp_m, align 8
  %dp_t    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 16
  %ti_u64  = load i64, ptr addrspace(1) %dp_t, align 8
  %dp_w    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 24
  %wt_u64  = load i64, ptr addrspace(1) %dp_w, align 8
  %dp_b    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 32
  %B       = load i32, ptr addrspace(1) %dp_b, align 4
  %Wd      = inttoptr i64 %wd_u64 to ptr addrspace(1)
  %mid_in  = inttoptr i64 %mi_u64 to ptr addrspace(1)
  %tok_idx = inttoptr i64 %ti_u64 to ptr addrspace(1)
  %wt_ptr  = inttoptr i64 %wt_u64 to ptr addrspace(1)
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
  %row_b   = mul i64 %nb64, {blk_bytes}
  %w_off   = mul i64 %row64, %row_b
  %wd_base = getelementptr inbounds i8, ptr addrspace(1) %Wd, i64 %w_off
  %x0_off  = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds i8, ptr addrspace(1) %mid_in, i64 %x0_off
  %x1_off  = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds i8, ptr addrspace(1) %mid_in, i64 %x1_off
  %k32_off = shl i64 %K64, 5
  %mid_sc  = getelementptr inbounds i8, ptr addrspace(1) %mid_in, i64 %k32_off""")
    for r in range(8):
        ir.raw(f"  %bp_t{r} = add i32 %half, {2*r}\n  %bp_a{r} = shl i32 %bp_t{r}, 2")
    ir.raw("  br i1 %has_hi, label %bloop_hi, label %bloop_lo")

    for hi in (True, False):
        sfx = "hi" if hi else "lo"
        n_tiles = 2 if hi else 1
        ir.raw(f"\nbloop_{sfx}:\n  %bi_{sfx} = phi i32 [ 0, %prep ], [ %bi_{sfx}_n, %bloop_{sfx}_end ]")
        for t in range(n_tiles):
            ir.raw(f"  %fa{t}_{sfx} = phi <8 x float> [ zeroinitializer, %prep ], [ %fa{t}_{sfx}_e, %bloop_{sfx}_end ]")
        ir.raw(f"""  %cbi_{sfx} = icmp ult i32 %bi_{sfx}, %nb
  br i1 %cbi_{sfx}, label %bbody_{sfx}, label %store_{sfx}

bbody_{sfx}:
  %bi64_{sfx} = zext i32 %bi_{sfx} to i64
  %boff_{sfx} = mul i64 %bi64_{sfx}, {blk_bytes}
  %blkd_{sfx} = getelementptr inbounds i8, ptr addrspace(1) %wd_base, i64 %boff_{sfx}
  %kb64_{sfx} = shl i64 %bi64_{sfx}, 8
  %px0b_{sfx} = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %kb64_{sfx}""")
        if hi:
            ir.raw(f"  %px1b_{sfx} = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %kb64_{sfx}")
        if variant == "iq1m":
            ir.raw(f"""  %pdsc_{sfx} = getelementptr inbounds i8, ptr addrspace(1) %blkd_{sfx}, i64 48
  %dscv_{sfx} = load <2 x i32>, ptr addrspace(1) %pdsc_{sfx}, align 2
  %dscl_{sfx} = extractelement <2 x i32> %dscv_{sfx}, i32 0
  %dsch_{sfx} = extractelement <2 x i32> %dscv_{sfx}, i32 1
  %dd_{sfx}   = call float @w12_iq1m_d(i32 %dscl_{sfx}, i32 %dsch_{sfx})""")
        else:
            ir.raw(f"""  %dd0_{sfx}  = call float @w4_load_f16(ptr addrspace(1) %blkd_{sfx})
  %dd_{sfx}   = fmul float %dd0_{sfx}, 1.250000e-01""")
        ir.raw(f"""  %k64_b0_{sfx} = shl i64 %bi64_{sfx}, 2
  br label %gloop_{sfx}

gloop_{sfx}:
  %gr_{sfx} = phi i32 [ 0, %bbody_{sfx} ], [ %gr_{sfx}_n, %gloop_{sfx} ]""")
        for t in range(n_tiles):
            ir.raw(f"  %sg{t}_{sfx} = phi <8 x float> [ %fa{t}_{sfx}, %bbody_{sfx} ], [ %sg{t}_{sfx}_n, %gloop_{sfx} ]")
        ir.raw(f"""  %gr64_{sfx}  = zext i32 %gr_{sfx} to i64
  %ib0_{sfx}   = shl i64 %gr64_{sfx}, 1
  %ib1_{sfx}   = or i64 %ib0_{sfx}, 1
  %k64_i_{sfx} = add i64 %k64_b0_{sfx}, %gr64_{sfx}
  %k64_o_{sfx} = shl i64 %k64_i_{sfx}, 5""")
        # 2 sub-blocks (64 elements) share ONE mid_sc! Accumulate both in i32!
        qacc = ["zeroinitializer"] * n_tiles
        for sb, ib_reg in enumerate((f"%ib0_{sfx}", f"%ib1_{sfx}")):
            k_off = ir.op(f"shl i64 {ib_reg}, 5")
            sc_l = f"%dscl_{sfx}" if variant == "iq1m" else ""
            sc_h = f"%dsch_{sfx}" if variant == "iq1m" else ""
            wb0, wb1, s0, s1 = emit_iq2_dequant_int(ir, variant, lds_sym, lds_sz, f"%blkd_{sfx}", ib_reg, sc_l, sc_h)
            for t in range(n_tiles):
                pxa = ir.op(f"getelementptr inbounds i8, ptr addrspace(1) %px{t}b_{sfx}, i64 {k_off}")
                pxb = ir.op(f"getelementptr inbounds i8, ptr addrspace(1) {pxa}, i64 16")
                xaa = ir.op(f"load <4 x i32>, ptr addrspace(1) {pxa}, align 16")
                xab = ir.op(f"load <4 x i32>, ptr addrspace(1) {pxb}, align 16")
                if variant == "iq2xxs":
                    a0 = ir.op(f"call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> {xaa}, i1 true, <4 x i32> {wb0}, <8 x i32> zeroinitializer, i1 false)")
                    a1 = ir.op(f"call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> {xab}, i1 true, <4 x i32> {wb1}, <8 x i32> {a0}, i1 false)")
                    qacc[t] = ir.op(f"call <8 x i32> @w12_mad_v8i32(<8 x i32> {qacc[t]}, <8 x i32> {a1}, i32 {s0})")
                else:
                    a0 = ir.op(f"call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> {xaa}, i1 true, <4 x i32> {wb0}, <8 x i32> zeroinitializer, i1 false)")
                    a1 = ir.op(f"call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> {xab}, i1 true, <4 x i32> {wb1}, <8 x i32> zeroinitializer, i1 false)")
                    m0 = ir.op(f"call <8 x i32> @w12_mad_v8i32(<8 x i32> {qacc[t]}, <8 x i32> {a0}, i32 {s0})")
                    qacc[t] = ir.op(f"call <8 x i32> @w12_mad_v8i32(<8 x i32> {m0}, <8 x i32> {a1}, i32 {s1})")
        for t in range(n_tiles):
            so = ir.op(f"add i64 %k64_o_{sfx}, %b{t}_64")
            ps = ir.op(f"getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 {so}")
            ls = ir.op(f"load float, ptr addrspace(1) {ps}, align 4")
            bs = ir.op(f"bitcast float {ls} to i32")
            fv = f"%sg{t}_{sfx}"
            for r in range(8):
                sr = ir.bperm_i32_to_f32(f"%bp_a{r}", bs)
                qi = ir.op(f"extractelement <8 x i32> {qacc[t]}, i32 {r}")
                qf = ir.op(f"sitofp i32 {qi} to float")
                sc = ir.op(f"fmul float {sr}, %dd_{sfx}")
                fo = ir.op(f"extractelement <8 x float> {fv}, i32 {r}")
                fn = ir.op(f"call float @llvm.fma.f32(float {sc}, float {qf}, float {fo})")
                fv = ir.op(f"insertelement <8 x float> {fv}, float {fn}, i32 {r}")
            ir.raw(f"  %sg{t}_{sfx}_n = bitcast <8 x float> {fv} to <8 x float>")
        ir.raw(f"""  %gr_{sfx}_n = add i32 %gr_{sfx}, 1
  %gr_{sfx}_c = icmp ult i32 %gr_{sfx}_n, 4
  br i1 %gr_{sfx}_c, label %gloop_{sfx}, label %bloop_{sfx}_end

bloop_{sfx}_end:""")
        for t in range(n_tiles):
            ir.raw(f"  %fa{t}_{sfx}_e = phi <8 x float> [ %sg{t}_{sfx}_n, %gloop_{sfx} ]")
        ir.raw(f"""  %bi_{sfx}_n = add i32 %bi_{sfx}, 1
  br label %bloop_{sfx}

store_{sfx}:
  br i1 %row_ok, label %do_st_{sfx}, label %exit
do_st_{sfx}:""")
        for t in range(n_tiles):
            for r in range(8):
                ir.raw(f"""  %ob{t}_{r}_{sfx} = add i32 %half, {t*16 + 2*r}
  %ok{t}_{r}_{sfx} = icmp ult i32 %ob{t}_{r}_{sfx}, %B
  br i1 %ok{t}_{r}_{sfx}, label %st{t}_{r}_{sfx}, label %nx{t}_{r}_{sfx}
st{t}_{r}_{sfx}:""")
                ae = ir.op(f"extractelement <8 x float> %fa{t}_{sfx}, i32 {r}")
                ob64 = ir.op(f"zext i32 %ob{t}_{r}_{sfx} to i64")
                pwt = ir.op(f"getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 {ob64}")
                wt = ir.op(f"load float, ptr addrspace(1) {pwt}, align 4")
                ptk = ir.op(f"getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 {ob64}")
                tk32 = ir.op(f"load i32, ptr addrspace(1) {ptk}, align 4")
                tk64 = ir.op(f"zext i32 {tk32} to i64")
                ym = ir.op(f"mul i64 {tk64}, %M64")
                yi = ir.op(f"add i64 {ym}, %row64")
                yp = ir.op(f"getelementptr inbounds float, ptr addrspace(1) %y, i64 {yi}")
                yv = ir.op(f"fmul float {ae}, {wt}")
                ir.raw(f'  %_at{t}_{r}_{sfx} = atomicrmw fadd ptr addrspace(1) {yp}, float {yv} syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99\n  br label %nx{t}_{r}_{sfx}\nnx{t}_{r}_{sfx}:')
        ir.raw("  br label %exit")
    ir.raw("\nexit:\n  ret void\n}")
    return ir.text()


def emit_f32_wmma32() -> str:
    """Fast 64x32 FP16-WMMA GEMM for GGML_T_F32 router (ffn_gate_inp 384x5120): 30x faster than k_f32_b16!"""
    ir = IR()
    ir.raw("""
; ============================================================================
; Wave 12C: ds41_gemm_f32_wmma32_tiled_w32 — 64 rows x 32 tokens FP32->FP16 WMMA
; ============================================================================
define amdgpu_kernel void @ds41_gemm_f32_wmma32_tiled_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %M, i32 %K, i32 %B, float %scale, i32 %add_flag) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %l16   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4
  %B_p31 = add i32 %B, 31
  %n_bt  = lshr i32 %B_p31, 5
  %m_wg  = udiv i32 %gid, %n_bt
  %b_wg  = urem i32 %gid, %n_bt
  %b_base = shl i32 %b_wg, 5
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
  %b0_raw  = add i32 %b_base, %l16
  %b0_ok   = icmp ult i32 %b0_raw, %B
  %b0_cl   = select i1 %b0_ok, i32 %b0_raw, i32 %B_m1
  %b1_raw  = add i32 %b0_raw, 16
  %b1_ok   = icmp ult i32 %b1_raw, %B
  %b1_cl   = select i1 %b1_ok, i32 %b1_raw, i32 %B_m1
  %nb      = lshr i32 %K, 5
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %row64   = zext i32 %row to i64
  %b0_64   = zext i32 %b0_cl to i64
  %b1_64   = zext i32 %b1_cl to i64
  %w_off   = mul i64 %row64, %K64
  %w_base  = getelementptr inbounds float, ptr addrspace(1) %W, i64 %w_off
  %x0_off  = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x0_off
  %x1_off  = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x1_off
  br label %bloop

bloop:
  %bi   = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc0 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc0_1, %bloop ]
  %acc1 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc1_1, %bloop ]
  %bi64 = zext i32 %bi to i64
  %kb64 = shl i64 %bi64, 5
  %pw0  = getelementptr inbounds float, ptr addrspace(1) %w_base, i64 %kb64
  %pw1  = getelementptr inbounds float, ptr addrspace(1) %pw0, i64 16
  %px0_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %kb64
  %px1_0 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %kb64
  %px0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 16
  %px1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 16
  %wb0   = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %pw0)
  %xa0_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_0)
  %acc0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_0, <16 x half> %wb0, <8 x float> %acc0)
  %xa1_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_0)
  %acc1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_0, <16 x half> %wb0, <8 x float> %acc1)
  %wb1   = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %pw1)
  %xa0_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_1)
  %acc0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_1, <16 x half> %wb1, <8 x float> %acc0_0)
  %xa1_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_1)
  %acc1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_1, <16 x half> %wb1, <8 x float> %acc1_0)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %done

done:
  br i1 %row_ok, label %do_st, label %exit
do_st:
  %do_add = icmp ne i32 %add_flag, 0
  %b_h0 = add i32 %b_base, %half
  %b_h1 = add i32 %b_h0, 16""")
    for t in range(2):
        for r in range(8):
            idx = t * 8 + r
            ir.raw(f"""  %yb{idx} = add i32 %b_h{t}, {2*r}
  %ok{idx} = icmp ult i32 %yb{idx}, %B
  br i1 %ok{idx}, label %st{idx}, label %nx{idx}
st{idx}:
  %fe{idx} = extractelement <8 x float> %acc{t}_1, i32 {r}
  %yv{idx} = fmul float %fe{idx}, %scale
  %yb64_{idx} = zext i32 %yb{idx} to i64
  %ym_{idx} = mul i64 %yb64_{idx}, %M64
  %yi_{idx} = add i64 %ym_{idx}, %row64
  %yp{idx} = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_{idx}
  br i1 %do_add, label %st{idx}_a, label %st{idx}_w
st{idx}_a:
  %yo{idx} = load float, ptr addrspace(1) %yp{idx}, align 4
  %ys{idx} = fadd float %yo{idx}, %yv{idx}
  store float %ys{idx}, ptr addrspace(1) %yp{idx}, align 4
  br label %nx{idx}
st{idx}_w:
  store float %yv{idx}, ptr addrspace(1) %yp{idx}, align 4
  br label %nx{idx}
nx{idx}:""")
    ir.raw("  br label %exit\n\nexit:\n  ret void\n}")
    return ir.text()


def emit_hc_mixes_wmma16() -> str:
    """Wave 13E: 1-launch 0-LDS 0-barrier WMMA16 hc_mix kernel for B > 8 (reads inpL 2x instead of 24x, 1 launch vs 410!)."""
    ir = IR()
    ir.raw("""
; ============================================================================
; Wave 13E: ds41_hc_mixes_wmma16_w32 — 24 rows x 16 tokens/WG FP16-WMMA + FP32 RMS
; Grid: ((B + 15) / 16) * 64 (wg_size = 64 = 2 waves: wave0=r0..15, wave1=r16..23)
; ============================================================================
define amdgpu_kernel void @ds41_hc_mixes_wmma16_w32(
    ptr addrspace(1) noalias readonly %inpL_b,
    ptr addrspace(1) noalias readonly %hc_fn,
    ptr addrspace(1) noalias %mixes_out_b,
    i32 %D4, i32 %B, float %norm_eps) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %l16   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4
  %w_m0  = shl i32 %wave, 4
  %m_raw = add i32 %w_m0, %l16
  %row_ok = icmp ult i32 %m_raw, 24
  %row   = select i1 %row_ok, i32 %m_raw, i32 23
  %b_base = shl i32 %gid, 4
  %b_raw = add i32 %b_base, %l16
  %B_m1  = sub i32 %B, 1
  %b_ok  = icmp ult i32 %b_raw, %B
  %b_cl  = select i1 %b_ok, i32 %b_raw, i32 %B_m1
  %nb    = lshr i32 %D4, 5
  %D64   = zext i32 %D4 to i64
  %row64 = zext i32 %row to i64
  %b64   = zext i32 %b_cl to i64
  %w_off = mul i64 %row64, %D64
  %w_base = getelementptr inbounds float, ptr addrspace(1) %hc_fn, i64 %w_off
  %x_off = mul i64 %b64, %D64
  %x_base = getelementptr inbounds float, ptr addrspace(1) %inpL_b, i64 %x_off
  br label %bloop

bloop:
  %bi   = phi i32 [ 0, %entry ], [ %bi_n, %bloop ]
  %acc  = phi <8 x float> [ zeroinitializer, %entry ], [ %acc_1, %bloop ]
  %ss   = phi float [ 0.0, %entry ], [ %ss_1, %bloop ]
  %bi64 = zext i32 %bi to i64
  %kb64 = shl i64 %bi64, 5
  %pw0  = getelementptr inbounds float, ptr addrspace(1) %w_base, i64 %kb64
  %pw1  = getelementptr inbounds float, ptr addrspace(1) %pw0, i64 16
  %px0  = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %kb64
  %px1  = getelementptr inbounds float, ptr addrspace(1) %px0, i64 16""")
    ss_cur = "%ss"
    for half_i, (px, pw, a_in, a_out) in enumerate((("%px0", "%pw0", "%acc", "%acc_0"), ("%px1", "%pw1", "%acc_0", "%acc_1"))):
        hv = "undef"
        for q in range(4):
            pq = px if q == 0 else ir.op(f"getelementptr inbounds float, ptr addrspace(1) {px}, i64 {q*4}")
            vq = ir.op(f"load <4 x float>, ptr addrspace(1) {pq}, align 16")
            for j in range(4):
                fe = ir.op(f"extractelement <4 x float> {vq}, i32 {j}")
                ss_cur = ir.op(f"call float @llvm.fma.f32(float {fe}, float {fe}, float {ss_cur})")
                fh = ir.op(f"fptrunc float {fe} to half")
                hv = ir.op(f"insertelement <16 x half> {hv}, half {fh}, i32 {q*4 + j}")
        wb = ir.op(f"call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) {pw})")
        ir.raw(f"  {a_out} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> {hv}, <16 x half> {wb}, <8 x float> {a_in})")
    ir.raw(f"""  %ss_1 = fadd float {ss_cur}, 0.0
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %done

done:
  %D4_f = uitofp i32 %D4 to float
  %mean = fdiv float %ss_1, %D4_f
  %var  = fadd float %mean, %norm_eps
  %sd   = call float @llvm.sqrt.f32(float %var)
  %ir_f = fdiv float 1.0, %sd
  %ir_i = bitcast float %ir_f to i32""")
    # Execute all 8 ds_bpermute calls BEFORE any divergent branch so ALL 32 lanes are active!
    for r in range(8):
        ir.raw(f"""  %ln{r} = add i32 %half, {2*r}
  %bp{r} = shl i32 %ln{r}, 2
  %ri{r} = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp{r}, i32 %ir_i)
  %rf{r} = bitcast i32 %ri{r} to float""")
    ir.raw("  br i1 %row_ok, label %do_st, label %exit\n\ndo_st:")
    for r in range(8):
        ir.raw(f"""  %ob{r} = add i32 %b_base, %ln{r}
  %ok{r} = icmp ult i32 %ob{r}, %B
  br i1 %ok{r}, label %st{r}, label %nx{r}
st{r}:
  %ae{r} = extractelement <8 x float> %acc_1, i32 {r}
  %yv{r} = fmul float %ae{r}, %rf{r}
  %ob64_{r} = zext i32 %ob{r} to i64
  %ym{r} = mul i64 %ob64_{r}, 24
  %yi{r} = add i64 %ym{r}, %row64
  %yp{r} = getelementptr inbounds float, ptr addrspace(1) %mixes_out_b, i64 %yi{r}
  store float %yv{r}, ptr addrspace(1) %yp{r}, align 4
  br label %nx{r}
nx{r}:""")
    ir.raw("  br label %exit\n\nexit:\n  ret void\n}")
    return ir.text()


def emit_hc_mixes_proj_b8() -> str:
    """Wave 13E: 1-launch exact-FP32 hc_mix for B = 1..8 (cuts hc_fn reads in half for B=7 DSpark decode!)."""
    ir = IR()
    ir.raw("""
@w13_hc_lds = internal unnamed_addr addrspace(3) global [128 x float] undef, align 16

define amdgpu_kernel void @ds41_hc_mixes_proj_b8_w32(
    ptr addrspace(1) noalias readonly %inpL_b,
    ptr addrspace(1) noalias readonly %hc_fn,
    ptr addrspace(1) noalias %mixes_out_b,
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
  %tid4 = shl i32 %tid, 2""")
    for b in range(8):
        ir.raw(f"""  %cb{b} = icmp ult i32 {b}, %B
  %xb{b}_off = mul i64 {b}, %D64
  %xb{b}_raw = getelementptr inbounds float, ptr addrspace(1) %inpL_b, i64 %xb{b}_off
  %xb{b} = select i1 %cb{b}, ptr addrspace(1) %xb{b}_raw, ptr addrspace(1) %inpL_b""")
    ir.raw("""  %has0 = icmp ult i32 %tid4, %D4
  br i1 %has0, label %loop, label %wred

loop:
  %i = phi i32 [ %tid4, %entry ], [ %i_n, %loop ]""")
    for b in range(8):
        ir.raw(f"  %ss{b}  = phi float [ 0.0, %entry ], [ %ss{b}_3, %loop ]\n  %dot{b} = phi float [ 0.0, %entry ], [ %dot{b}_3, %loop ]")
    ir.raw("""  %i64 = zext i32 %i to i64
  %pw  = getelementptr inbounds float, ptr addrspace(1) %wr, i64 %i64
  %wv  = load <4 x float>, ptr addrspace(1) %pw, align 16
  %w0  = extractelement <4 x float> %wv, i32 0
  %w1  = extractelement <4 x float> %wv, i32 1
  %w2  = extractelement <4 x float> %wv, i32 2
  %w3  = extractelement <4 x float> %wv, i32 3""")
    for b in range(8):
        ir.raw(f"""  %px{b} = getelementptr inbounds float, ptr addrspace(1) %xb{b}, i64 %i64
  %xv{b} = load <4 x float>, ptr addrspace(1) %px{b}, align 16
  %x{b}_0 = extractelement <4 x float> %xv{b}, i32 0
  %x{b}_1 = extractelement <4 x float> %xv{b}, i32 1
  %x{b}_2 = extractelement <4 x float> %xv{b}, i32 2
  %x{b}_3 = extractelement <4 x float> %xv{b}, i32 3
  %ss{b}_0 = call float @llvm.fma.f32(float %x{b}_0, float %x{b}_0, float %ss{b})
  %ss{b}_1 = call float @llvm.fma.f32(float %x{b}_1, float %x{b}_1, float %ss{b}_0)
  %ss{b}_2 = call float @llvm.fma.f32(float %x{b}_2, float %x{b}_2, float %ss{b}_1)
  %ss{b}_3 = call float @llvm.fma.f32(float %x{b}_3, float %x{b}_3, float %ss{b}_2)
  %dot{b}_0 = call float @llvm.fma.f32(float %x{b}_0, float %w0, float %dot{b})
  %dot{b}_1 = call float @llvm.fma.f32(float %x{b}_1, float %w1, float %dot{b}_0)
  %dot{b}_2 = call float @llvm.fma.f32(float %x{b}_2, float %w2, float %dot{b}_1)
  %dot{b}_3 = call float @llvm.fma.f32(float %x{b}_3, float %w3, float %dot{b}_2)""")
    ir.raw("""  %i_n = add i32 %i, 1024
  %more = icmp ult i32 %i_n, %D4
  br i1 %more, label %loop, label %wred

wred:""")
    for b in range(8):
        ir.raw(f"  %fs{b} = phi float [ 0.0, %entry ], [ %ss{b}_3, %loop ]\n  %fd{b} = phi float [ 0.0, %entry ], [ %dot{b}_3, %loop ]")
    for sh in (16, 8, 4, 2, 1):
        ir.raw(f"  %lx{sh} = xor i32 %lane, {sh}\n  %bp{sh} = shl i32 %lx{sh}, 2")
    for b in range(8):
        s_v, d_v = f"%fs{b}", f"%fd{b}"
        for sh in (16, 8, 4, 2, 1):
            sb = ir.op(f"bitcast float {s_v} to i32")
            sr = ir.op(f"call i32 @llvm.amdgcn.ds.bpermute(i32 %bp{sh}, i32 {sb})")
            sf = ir.op(f"bitcast i32 {sr} to float")
            s_v = ir.op(f"fadd float {s_v}, {sf}")
            db = ir.op(f"bitcast float {d_v} to i32")
            dr = ir.op(f"call i32 @llvm.amdgcn.ds.bpermute(i32 %bp{sh}, i32 {db})")
            df = ir.op(f"bitcast i32 {dr} to float")
            d_v = ir.op(f"fadd float {d_v}, {df}")
        ir.raw(f"  %ws{b} = fadd float {s_v}, 0.0\n  %wd{b} = fadd float {d_v}, 0.0")
    ir.raw("""  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %st_lds, label %sync_lds
st_lds:
  %wbase = shl i32 %wave, 4""")
    for b in range(8):
        ir.raw(f"""  %ls_i{b} = add i32 %wbase, {2*b}
  %ls_p{b} = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %ls_i{b}
  store float %ws{b}, ptr addrspace(3) %ls_p{b}, align 4
  %ld_i{b} = add i32 %wbase, {2*b + 1}
  %ld_p{b} = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %ld_i{b}
  store float %wd{b}, ptr addrspace(3) %ld_p{b}, align 4""")
    ir.raw("""  br label %sync_lds
sync_lds:
  call void @llvm.amdgcn.s.barrier()
  %is_t8 = icmp ult i32 %tid, %B
  br i1 %is_t8, label %fin, label %exit
fin:
  %t_ss0 = shl i32 %tid, 1
  %t_dd0 = add i32 %t_ss0, 1""")
    ss_tot, dd_tot = "0.0", "0.0"
    for w in range(8):
        is_idx = ir.op(f"add i32 %t_ss0, {w*16}")
        ps = ir.op(f"getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 {is_idx}")
        vs = ir.op(f"load float, ptr addrspace(3) {ps}, align 4")
        ss_tot = vs if w == 0 else ir.op(f"fadd float {ss_tot}, {vs}")
        id_idx = ir.op(f"add i32 %t_dd0, {w*16}")
        pd = ir.op(f"getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 {id_idx}")
        vd = ir.op(f"load float, ptr addrspace(3) {pd}, align 4")
        dd_tot = vd if w == 0 else ir.op(f"fadd float {dd_tot}, {vd}")
    ir.raw(f"""  %D4_f = uitofp i32 %D4 to float
  %mean = fdiv float {ss_tot}, %D4_f
  %var  = fadd float %mean, %norm_eps
  %sd   = call float @llvm.sqrt.f32(float %var)
  %outv = fdiv float {dd_tot}, %sd
  %t64  = zext i32 %tid to i64
  %o_b  = mul i64 %t64, 24
  %o_i  = add i64 %o_b, %r64
  %po   = getelementptr inbounds float, ptr addrspace(1) %mixes_out_b, i64 %o_i
  store float %outv, ptr addrspace(1) %po, align 4
  br label %exit
exit:
  ret void
}}""")
    return ir.text()


def main():
    p = pathlib.Path("src/kernels/gfx1151/ds41_wave12.ll")
    base = p.read_text()
    if MARKER in base:
        base = base.split(MARKER)[0].rstrip() + "\n"
    out = (
        base
        + emit_header()
        + emit_quant_q8_256()
        + emit_q5k_wmma32_i8(grouped=False)
        + emit_q5k_wmma32_i8(grouped=True)
        + emit_f32_wmma32()
        + emit_moe_gu_i8("iq1m")
        + emit_moe_gu_i8("iq2xxs")
        + emit_moe_gu_i8("iq2xs")
        + emit_moe_dn_i8("iq1m")
        + emit_moe_dn_i8("iq2xxs")
        + emit_moe_dn_i8("iq2xs")
        + emit_hc_mixes_wmma16()
        + emit_hc_mixes_proj_b8()
    )
    p.write_text(out)
    print(f"Wrote {len(out.splitlines())} lines to {p}")


if __name__ == "__main__":
    main()
