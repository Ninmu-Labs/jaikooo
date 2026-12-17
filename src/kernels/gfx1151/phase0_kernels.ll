; jaikooo Phase 0 gfx1151 (RDNA 3.5) GPU kernels
; Compiled directly to native Wave32 gfx1151 machine code via system libLLVM.so
;
; 1. vec_add:    c[i] = a[i] + b[i]  (numerical & AQL bring-up verification)
; 2. bw_probe:   Coalesced 128-bit (float4 / global_load_b128) streaming read
;                across all 40 CUs to saturate Strix Halo's 256-bit LPDDR5X bus!

target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

; Kernel 1: vec_add (workgroup size 256)
define amdgpu_kernel void @vec_add(
    ptr addrspace(1) noalias readonly %a,
    ptr addrspace(1) noalias readonly %b,
    ptr addrspace(1) noalias writeonly %c,
    i32 %n) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %base = shl i32 %gid, 8
  %idx = add i32 %base, %tid
  %cmp = icmp ult i32 %idx, %n
  br i1 %cmp, label %do_work, label %done

do_work:
  %idx64 = zext i32 %idx to i64
  %pa = getelementptr inbounds float, ptr addrspace(1) %a, i64 %idx64
  %pb = getelementptr inbounds float, ptr addrspace(1) %b, i64 %idx64
  %pc = getelementptr inbounds float, ptr addrspace(1) %c, i64 %idx64
  %va = load float, ptr addrspace(1) %pa, align 4
  %vb = load float, ptr addrspace(1) %pb, align 4
  %vc = fadd float %va, %vb
  store float %vc, ptr addrspace(1) %pc, align 4
  br label %done

done:
  ret void
}

; Kernel 2: bw_probe — 4x unrolled 128-bit coalesced vector loads (global_load_b128)
; Each thread streams across strided 16-byte chunks:
;   grid_stride = num_groups * 256 (each thread handles 4x <4 x float> = 64B per loop iter)
define amdgpu_kernel void @bw_probe(
    ptr addrspace(1) noalias readonly %src,
    ptr addrspace(1) noalias writeonly %out,
    i64 %num_vec4,
    i64 %grid_stride) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %base = shl i32 %gid, 8
  %idx32 = add i32 %base, %tid
  %idx0 = zext i32 %idx32 to i64
  %stride2 = shl i64 %grid_stride, 1
  %stride3 = add i64 %stride2, %grid_stride
  %stride4 = shl i64 %grid_stride, 2
  %limit4 = sub i64 %num_vec4, %stride3
  br label %loop_cond

loop_cond:
  %i = phi i64 [ %idx0, %entry ], [ %i_next, %loop_body ]
  %acc = phi <4 x float> [ zeroinitializer, %entry ], [ %acc3, %loop_body ]
  %cond = icmp ult i64 %i, %limit4
  br i1 %cond, label %loop_body, label %tail_cond

loop_body:
  %p0 = getelementptr inbounds <4 x float>, ptr addrspace(1) %src, i64 %i
  %i1 = add i64 %i, %grid_stride
  %p1 = getelementptr inbounds <4 x float>, ptr addrspace(1) %src, i64 %i1
  %i2 = add i64 %i, %stride2
  %p2 = getelementptr inbounds <4 x float>, ptr addrspace(1) %src, i64 %i2
  %i3 = add i64 %i, %stride3
  %p3 = getelementptr inbounds <4 x float>, ptr addrspace(1) %src, i64 %i3

  %v0 = load <4 x float>, ptr addrspace(1) %p0, align 16
  %v1 = load <4 x float>, ptr addrspace(1) %p1, align 16
  %v2 = load <4 x float>, ptr addrspace(1) %p2, align 16
  %v3 = load <4 x float>, ptr addrspace(1) %p3, align 16

  %acc0 = fadd <4 x float> %acc, %v0
  %acc1 = fadd <4 x float> %acc0, %v1
  %acc2 = fadd <4 x float> %acc1, %v2
  %acc3 = fadd <4 x float> %acc2, %v3

  %i_next = add i64 %i, %stride4
  br label %loop_cond

tail_cond:
  %j = phi i64 [ %i, %loop_cond ], [ %j_next, %tail_body ]
  %tacc = phi <4 x float> [ %acc, %loop_cond ], [ %tacc1, %tail_body ]
  %tcond = icmp ult i64 %j, %num_vec4
  br i1 %tcond, label %tail_body, label %finish

tail_body:
  %pt = getelementptr inbounds <4 x float>, ptr addrspace(1) %src, i64 %j
  %vt = load <4 x float>, ptr addrspace(1) %pt, align 16
  %tacc1 = fadd <4 x float> %tacc, %vt
  %j_next = add i64 %j, %grid_stride
  br label %tail_cond

finish:
  ; Sum the 4 lanes and write 1 scalar per thread to prevent dead-code elimination
  %e0 = extractelement <4 x float> %tacc, i32 0
  %e1 = extractelement <4 x float> %tacc, i32 1
  %e2 = extractelement <4 x float> %tacc, i32 2
  %e3 = extractelement <4 x float> %tacc, i32 3
  %s01 = fadd float %e0, %e1
  %s23 = fadd float %e2, %e3
  %sum = fadd float %s01, %s23
  %po = getelementptr inbounds float, ptr addrspace(1) %out, i64 %idx0
  store float %sum, ptr addrspace(1) %po, align 4
  ret void
}

declare i32 @llvm.amdgcn.workitem.id.x() #1
declare i32 @llvm.amdgcn.workgroup.id.x() #1

attributes #0 = { "amdgpu-flat-work-group-size"="256,256" "amdgpu-waves-per-eu"="4,16" }
attributes #1 = { nounwind readnone speculatable willreturn }
